# -*- coding: utf-8 -*-
"""屏幕图像质量评价系统 —— 单体 Flask 服务（后端 + 页面）。

启动方式与版权检测系统一致：

    python app.py

然后浏览器访问 http://127.0.0.1:5000/ （用户端）与 /admin （管理端）。
不再依赖独立运行的 Vue 前端工程。
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

from flask import Flask, jsonify, make_response, render_template, request, send_file
from PIL import Image

import hash_library
import iqa_predictor

MAX_UPLOAD_MB = int(os.getenv('IQA_MAX_UPLOAD_MB', '20'))
MAX_BATCH_FILES = int(os.getenv('IQA_MAX_BATCH_FILES', '200'))
SERVER_PORT = int(os.getenv('IQA_PORT', '5000'))
ADMIN_STORE_PATH = os.path.join('logs', 'admin_store.json')

SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')
GRADE_ORDER = ('卓越', '良好', '一般', '较差')
GRADE_MIN = {'卓越': 80.0, '良好': 60.0, '一般': 40.0}

MODEL_CACHE = {}
MODEL_LOCK = threading.Lock()
ADMIN_LOCK = threading.Lock()

MODEL_REGISTRY: List[dict] = iqa_predictor.discover_models()


def pick_default_model(registry: List[dict]) -> Optional[str]:
    """优先正式训练的 ScreenHash 模型，其次 legacy，最后 smoke。"""
    for item in registry:
        if item['kind'] == 'screenhash' and item.get('status') != 'smoke':
            return item['id']
    for item in registry:
        if item['kind'] == 'legacy':
            return item['id']
    return registry[0]['id'] if registry else None


DEFAULT_MODEL_ID = os.getenv('IQA_DEFAULT_MODEL') or pick_default_model(MODEL_REGISTRY)
DEFAULT_MODEL_KIND = next(
    (item['kind'] for item in MODEL_REGISTRY if item['id'] == DEFAULT_MODEL_ID), 'unknown'
)

GLOBAL_DATA = {'admin_store': {'tasks': [], 'reports': []}}

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024 * 4


@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization, X-Requested-With'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response


def cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------
# 模型与推理
# --------------------------------------------------------------------------
def resolve_model_info(model_id: Optional[str] = None) -> dict:
    if not MODEL_REGISTRY:
        raise LookupError('未找到可用模型权重，请在 pretrained/ 或 models_contrastive/ 中放置权重文件')
    selected = model_id or DEFAULT_MODEL_ID
    for item in MODEL_REGISTRY:
        if item['id'] == selected or item['path'] == selected:
            return item
    raise LookupError(f'未知模型: {selected}')


def get_predictor(model_id: Optional[str] = None):
    info = resolve_model_info(model_id)
    with MODEL_LOCK:
        predictor = MODEL_CACHE.get(info['id'])
        if predictor is None:
            predictor = iqa_predictor.load_predictor(info)
            MODEL_CACHE[info['id']] = predictor
    return predictor, info


LEGACY_GRADE_ALIASES = {
    '优': '卓越',
    '良': '良好',
    '中': '一般',
    '差': '较差',
}


def normalize_grade(grade: Optional[str]) -> str:
    """兼容历史数据中的旧等级名称。"""
    if not grade:
        return '较差'
    return LEGACY_GRADE_ALIASES.get(grade, grade)


def grade_for_score(score: float) -> str:
    if score >= GRADE_MIN['卓越']:
        return '卓越'
    if score >= GRADE_MIN['良好']:
        return '良好'
    if score >= GRADE_MIN['一般']:
        return '一般'
    return '较差'


def build_quality_assessment(score: float, grade: str) -> dict:
    """把模型分数翻译成普通用户能直接使用的结论。"""
    grade = normalize_grade(grade)
    if grade == '卓越':
        return {
            'level': '卓越',
            'title': '画质卓越',
            'reason': f'清晰度、细节保留与色彩表现均处于顶尖水平（评分 {score}）。',
            'recommendation': '可直接用于展示或交付，建议保留原图作为母版以备二次处理。',
            'alert_type': 'success',
        }
    if grade == '良好':
        return {
            'level': '良好',
            'title': '画质良好',
            'reason': f'整体观感稳定，仅存在轻微模糊或压缩痕迹（评分 {score}）。',
            'recommendation': '可用于常规场景；若用于大屏或印刷，建议换用更高分辨率素材。',
            'alert_type': 'success',
        }
    if grade == '一般':
        return {
            'level': '一般',
            'title': '画质一般',
            'reason': f'细节丢失或噪声较明显，主观观感已受影响（评分 {score}）。',
            'recommendation': '建议重新截屏或更换素材；如必须使用，可先做轻度锐化与降噪。',
            'alert_type': 'warning',
        }
    return {
        'level': '较差',
        'title': '画质较差',
        'reason': f'画面明显模糊、马赛克或块效应严重（评分 {score}）。',
        'recommendation': '不建议用于正式场景，请重新采集或替换为高清素材。',
        'alert_type': 'error',
    }


def validate_upload(file) -> None:
    if file is None or not file.filename:
        raise ValueError('未收到文件')
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f'不支持的图片格式: {ext or "未知"}，仅支持 jpg / jpeg / png / bmp')


def save_upload(file, tmp_paths: List[str]) -> str:
    validate_upload(file)
    suffix = Path(file.filename).suffix.lower() or '.jpg'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name
        tmp_paths.append(tmp_path)
        content = file.read()
        if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
            raise ValueError(f'文件超过 {MAX_UPLOAD_MB} MB 限制')
        tmp.write(content)

    try:
        with Image.open(tmp_path) as image:
            image.verify()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f'无效的图片文件: {exc}') from exc
    return tmp_path


def build_analyze_response(filename: str, result: dict, info: dict, predictor) -> dict:
    score = round(float(result.get('score', 0.0)), 2)
    grade = grade_for_score(score)
    return {
        'success': True,
        'filename': filename,
        'model': info['id'],
        'model_kind': info['kind'],
        'score': score,
        'grade': grade,
        'hash_hex': result.get('hash_hex'),
        'hash_binary': result.get('hash_binary'),
        'hash_bits': result.get('hash_bits') or info.get('hash_bits'),
        'time_ms': round(float(result.get('time', 0.0)) * 1000, 2),
        'device': str(predictor.device),
        'quality_assessment': build_quality_assessment(score, grade),
    }


def run_analysis(file, model_id: Optional[str] = None) -> dict:
    predictor, info = get_predictor(model_id)
    tmp_paths: List[str] = []
    try:
        tmp_path = save_upload(file, tmp_paths)
        result = predictor.predict(tmp_path)
        return build_analyze_response(file.filename or 'unknown', result, info, predictor)
    finally:
        for path in tmp_paths:
            if os.path.exists(path):
                os.remove(path)

# --------------------------------------------------------------------------
# 管理端数据存储
# --------------------------------------------------------------------------
def now_str() -> str:
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def default_admin_store() -> dict:
    return {'tasks': [], 'reports': []}


def load_admin_store() -> None:
    os.makedirs(os.path.dirname(ADMIN_STORE_PATH) or '.', exist_ok=True)
    if not os.path.exists(ADMIN_STORE_PATH):
        GLOBAL_DATA['admin_store'] = default_admin_store()
        save_admin_store()
        return
    try:
        with open(ADMIN_STORE_PATH, 'r', encoding='utf-8') as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError('管理端数据格式异常')
        loaded.setdefault('tasks', [])
        loaded.setdefault('reports', [])
        GLOBAL_DATA['admin_store'] = loaded
    except Exception as exc:  # noqa: BLE001
        print(f'管理端数据加载失败，使用空数据: {exc}')
        GLOBAL_DATA['admin_store'] = default_admin_store()


def save_admin_store() -> None:
    with open(ADMIN_STORE_PATH, 'w', encoding='utf-8') as handle:
        json.dump(GLOBAL_DATA['admin_store'], handle, ensure_ascii=False, indent=2)


def create_report_record(filename: str, analysis_result: dict, source: str = 'user',
                         task_id: Optional[str] = None) -> dict:
    report_no = f"QAR-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    quality = analysis_result['quality_assessment']
    report = {
        'report_no': report_no,
        'created_at': now_str(),
        'source': source,
        'task_id': task_id,
        'image_name': filename,
        'model_id': analysis_result['model'],
        'model_kind': analysis_result['model_kind'],
        'score': analysis_result['score'],
        'grade': analysis_result['grade'],
        'hash_hex': analysis_result.get('hash_hex'),
        'hash_bits': analysis_result.get('hash_bits'),
        'time_ms': analysis_result['time_ms'],
        'reason': quality['reason'],
        'recommendation': quality['recommendation'],
        'handling_status': '待处理',
        'updated_at': now_str(),
    }

    with ADMIN_LOCK:
        GLOBAL_DATA['admin_store']['reports'].insert(0, report)
        GLOBAL_DATA['admin_store']['reports'] = GLOBAL_DATA['admin_store']['reports'][:500]
        save_admin_store()
    return report


def summarize_admin_data(tasks: List[dict], reports: List[dict]) -> dict:
    today = datetime.now().date()
    seven_days_ago = datetime.now() - timedelta(days=7)

    grade_counts = {grade: 0 for grade in GRADE_ORDER}
    handling_counts = {}
    reports_today = 0
    reports_7d = 0
    score_sum = 0.0
    low_quality = []

    for report in reports:
        grade = normalize_grade(report.get('grade')) if report.get('grade') else grade_for_score(float(report.get('score', 0.0)))
        grade_counts[grade] = grade_counts.get(grade, 0) + 1

        status = report.get('handling_status', '待处理')
        handling_counts[status] = handling_counts.get(status, 0) + 1

        try:
            score_sum += float(report.get('score', 0.0))
        except (TypeError, ValueError):
            pass

        if grade in ('一般', '较差'):
            low_quality.append({
                'image_name': report.get('image_name', ''),
                'score': report.get('score', 0),
                'grade': grade,
            })

        try:
            created_dt = datetime.strptime(report.get('created_at', ''), '%Y-%m-%d %H:%M:%S')
            if created_dt.date() == today:
                reports_today += 1
            if created_dt >= seven_days_ago:
                reports_7d += 1
        except ValueError:
            continue

    task_status_counts = {}
    for task in tasks:
        status = task.get('status', '未知')
        task_status_counts[status] = task_status_counts.get(status, 0) + 1

    total_reports = len(reports)
    low_quality.sort(key=lambda item: float(item.get('score', 0) or 0))

    return {
        'total_reports': total_reports,
        'reports_today': reports_today,
        'reports_7d': reports_7d,
        'avg_score': round(score_sum / total_reports, 2) if total_reports else 0,
        'low_quality_ratio': round(len(low_quality) / total_reports * 100, 2) if total_reports else 0,
        'grade_counts': grade_counts,
        'handling_counts': handling_counts,
        'task_status_counts': task_status_counts,
        'low_quality_samples': low_quality[:5],
    }

# --------------------------------------------------------------------------
# 页面路由
# --------------------------------------------------------------------------
@app.route('/')
def index():
    """用户端：单图质量评价。"""
    return render_template('index.html')


@app.route('/admin')
def admin_page():
    """管理端：批量任务、报告中心、分析看板。"""
    return render_template('admin.html')


@app.route('/noop-upload', methods=['POST'])
def noop_upload():
    """兼容前端上传组件的占位接口。"""
    return jsonify({'ok': True}), 200


# --------------------------------------------------------------------------
# 业务接口
# --------------------------------------------------------------------------
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'success': True,
        'status': 'ok',
        'service': 'ScreenHash-IQA',
        'default_model': DEFAULT_MODEL_ID,
        'default_model_kind': DEFAULT_MODEL_KIND,
        'models': len(MODEL_REGISTRY),
        'device': 'cuda' if cuda_available() else 'cpu',
    })


@app.route('/api/models', methods=['GET'])
def list_models():
    return jsonify({
        'success': True,
        'default_model': DEFAULT_MODEL_ID,
        'count': len(MODEL_REGISTRY),
        'models': MODEL_REGISTRY,
    })


@app.route('/api/info', methods=['GET'])
def model_info():
    model_id = request.args.get('model')
    try:
        predictor, info = get_predictor(model_id)
    except LookupError as exc:
        return jsonify({'error': str(exc)}), 503
    return jsonify({
        'success': True,
        'model': info,
        'device': str(predictor.device),
        'supported_formats': list(SUPPORTED_EXTENSIONS),
        'max_upload_mb': MAX_UPLOAD_MB,
        'grade_thresholds': GRADE_MIN,
    })


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """单图质量评价：返回分数、等级、64 位哈希与结论。"""
    if 'file' not in request.files:
        return jsonify({'error': '请上传一张图片'}), 400

    model_id = request.form.get('model') or request.args.get('model')
    try:
        result = run_analysis(request.files['file'], model_id)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except LookupError as exc:
        return jsonify({'error': str(exc)}), 503
    except Exception as exc:  # noqa: BLE001
        return jsonify({'error': f'分析失败: {exc}'}), 500

    result['report'] = create_report_record(result['filename'], result, source='user')
    result['matches'] = hash_library.LIBRARY.search(result['hash_hex'], result['model'])
    return jsonify(result)


@app.route('/api/analyze/batch', methods=['POST'])
def analyze_batch():
    files = request.files.getlist('files')
    if not files:
        return jsonify({'error': '请至少上传一张图片'}), 400
    if len(files) > MAX_BATCH_FILES:
        return jsonify({'error': f'一次最多 {MAX_BATCH_FILES} 张图片'}), 400

    model_id = request.form.get('model') or None
    results = []
    for file in files:
        try:
            results.append(run_analysis(file, model_id))
        except Exception as exc:  # noqa: BLE001
            results.append({
                'success': False,
                'filename': file.filename,
                'error': str(exc),
            })
    return jsonify({'success': True, 'total': len(files), 'results': results})


@app.route('/api/hash/compare', methods=['POST'])
def compare_hashes():
    payload = request.get_json(silent=True) or {}
    hash_a = payload.get('hash_a') or payload.get('hash1')
    hash_b = payload.get('hash_b') or payload.get('hash2')
    if not hash_a or not hash_b:
        return jsonify({'error': '需要提供 hash_a 与 hash_b'}), 400
    try:
        distance = iqa_predictor.hamming_distance(hash_a, hash_b)
        bit_length = len(iqa_predictor.hex_to_bits(hash_a))
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    return jsonify({
        'success': True,
        'hamming_distance': distance,
        'bit_length': bit_length,
        'similarity': round(1.0 - distance / bit_length, 4),
    })


@app.route('/api/library/add', methods=['POST'])
def library_add():
    """质量评价 + 哈希入库：把上传的图片评价后写入哈希库。支持一次多张。"""
    files = request.files.getlist('files') or ([request.files['file']] if 'file' in request.files else [])
    if not files:
        return jsonify({'error': '请至少上传一张图片'}), 400
    if len(files) > MAX_BATCH_FILES:
        return jsonify({'error': f'一次最多 {MAX_BATCH_FILES} 张图片'}), 400

    model_id = request.form.get('model') or None
    added, failed = [], []
    for file in files:
        tmp_paths = []
        try:
            predictor, info = get_predictor(model_id)
            path = save_upload(file, tmp_paths)
            result = build_analyze_response(file.filename, predictor.predict(path), info, predictor)
            if not result.get('hash_hex'):
                raise ValueError('当前模型未输出哈希')
            added.extend(hash_library.LIBRARY.add([{
                'image_name': result['filename'],
                'model_id': result['model'],
                'hash_hex': result['hash_hex'],
                'score': result['score'],
                'grade': result['grade'],
                'image_path': path,
            }]))
        except Exception as exc:  # noqa: BLE001
            failed.append({'filename': file.filename, 'error': str(exc)})
        finally:
            for path in tmp_paths:
                if os.path.exists(path):
                    os.remove(path)
    return jsonify({
        'success': True,
        'added_count': len(added),
        'failed_files': failed,
        'entries': added,
        'library_total': hash_library.LIBRARY.stats()['total'],
    })


@app.route('/api/library/<entry_id>/image', methods=['GET'])
def library_image(entry_id):
    path = hash_library.LIBRARY.image_path(entry_id)
    if not path:
        return jsonify({'error': '该记录没有保存图片，请重新上传入库'}), 404
    return send_file(os.path.abspath(path))


@app.route('/api/library/<entry_id>/analyze', methods=['POST'])
def library_analyze(entry_id):
    entry = hash_library.LIBRARY.get(entry_id)
    path = hash_library.LIBRARY.image_path(entry_id)
    if not entry or not path:
        return jsonify({'error': '该记录没有保存图片，请重新上传入库'}), 404
    try:
        predictor, info = get_predictor(entry['model_id'])
        result = build_analyze_response(entry['image_name'], predictor.predict(path), info, predictor)
        result['report'] = create_report_record(result['filename'], result, source='library')
        result['matches'] = hash_library.LIBRARY.search(
            result['hash_hex'], result['model'], exclude_id=entry_id)
        result['image_url'] = f'/api/library/{entry_id}/image'
        return jsonify(result)
    except LookupError as exc:
        return jsonify({'error': str(exc)}), 503
    except Exception as exc:
        return jsonify({'error': f'评价失败: {exc}'}), 500


@app.route('/api/library/stats', methods=['GET'])
def library_stats():
    return jsonify({'success': True, **hash_library.LIBRARY.stats()})


@app.route('/api/library/search', methods=['POST'])
def library_search():
    """以图搜图：评价查询图片、提取哈希，在库中按汉明距离升序返回 top_k。

    表单字段：file（查询图）、model（可选）、top_k（默认 5）。
    也可直接传 JSON {"hash_hex": "...", "model": "...", "top_k": 5} 跳过图片推理。
    """
    payload = request.get_json(silent=True) or {}
    try:
        top_k = int(request.form.get('top_k') or payload.get('top_k') or 5)
    except ValueError:
        return jsonify({'error': 'top_k 必须为整数'}), 400
    top_k = max(1, min(top_k, 100))

    model_id = request.form.get('model') or payload.get('model') or None
    query_info = None

    if 'file' in request.files:
        try:
            result = run_analysis(request.files['file'], model_id)
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        except LookupError as exc:
            return jsonify({'error': str(exc)}), 503
        except Exception as exc:  # noqa: BLE001
            return jsonify({'error': f'分析失败: {exc}'}), 500
        query_hash = result.get('hash_hex')
        query_info = {
            'image_name': result['filename'],
            'score': result['score'],
            'grade': result['grade'],
        }
        model_used = result['model']
    else:
        query_hash = payload.get('hash_hex')
        model_used = model_id or DEFAULT_MODEL_ID

    if not query_hash:
        return jsonify({'error': '请上传查询图片或提供 hash_hex'}), 400

    try:
        matches = hash_library.LIBRARY.search(query_hash, model_used, top_k=top_k)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400

    return jsonify({
        'success': True,
        'model': model_used,
        'query': query_info,
        'query_hash_hex': query_hash,
        'top_k': top_k,
        'library_total': hash_library.LIBRARY.stats()['total'],
        'matches': matches,
    })


# 兼容旧前端命名
@app.route('/api/predict', methods=['POST'])
def predict_compat():
    return analyze()


@app.route('/api/predict/batch', methods=['POST'])
def predict_batch_compat():
    return analyze_batch()


# --------------------------------------------------------------------------
# 管理端接口
# --------------------------------------------------------------------------
@app.route('/api/admin/dashboard', methods=['GET'])
def admin_dashboard():
    with ADMIN_LOCK:
        tasks = copy.deepcopy(GLOBAL_DATA['admin_store'].get('tasks', []))
        reports = copy.deepcopy(GLOBAL_DATA['admin_store'].get('reports', []))

    return jsonify({
        'tasks': tasks[:100],
        'reports': reports[:200],
        'stats': summarize_admin_data(tasks, reports),
    })


@app.route('/api/admin/batch-detect', methods=['POST'])
def admin_batch_detect():
    files = request.files.getlist('files')
    if not files:
        return jsonify({'error': '请至少上传一张图片'}), 400
    if len(files) > MAX_BATCH_FILES:
        return jsonify({'error': f'一次最多 {MAX_BATCH_FILES} 张图片'}), 400

    model_id = DEFAULT_MODEL_ID
    task_id = f"TASK-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    task = {
        'task_id': task_id,
        'created_at': now_str(),
        'updated_at': now_str(),
        'status': '处理中',
        'total_files': len(files),
        'success_count': 0,
        'failed_count': 0,
        'low_quality_count': 0,
        'model_id': model_id,
        'message': '',
        'failed_files': [],
    }

    with ADMIN_LOCK:
        GLOBAL_DATA['admin_store']['tasks'].insert(0, task)
        GLOBAL_DATA['admin_store']['tasks'] = GLOBAL_DATA['admin_store']['tasks'][:200]
        save_admin_store()

    created_reports = []
    failed_files = []
    low_quality_count = 0

    for file in files:
        try:
            result = run_analysis(file, model_id)
            report = create_report_record(file.filename, result, source='admin', task_id=task_id)
            created_reports.append(report['report_no'])
            if result['grade'] in ('一般', '较差'):
                low_quality_count += 1
        except Exception as exc:  # noqa: BLE001
            failed_files.append({'filename': file.filename, 'error': str(exc)})

    final_status = '完成'
    if failed_files and created_reports:
        final_status = '部分失败'
    elif failed_files and not created_reports:
        final_status = '失败'

    with ADMIN_LOCK:
        for item in GLOBAL_DATA['admin_store']['tasks']:
            if item['task_id'] == task_id:
                item['updated_at'] = now_str()
                item['status'] = final_status
                item['success_count'] = len(created_reports)
                item['failed_count'] = len(failed_files)
                item['low_quality_count'] = low_quality_count
                item['message'] = f'批量任务完成，成功 {len(created_reports)} 张，低质量 {low_quality_count} 张。'
                item['failed_files'] = failed_files[:20]
                task = copy.deepcopy(item)
                break
        save_admin_store()

    return jsonify({
        'task': task,
        'created_report_count': len(created_reports),
        'failed_files': failed_files,
    })


@app.route('/api/admin/reports/<report_no>/status', methods=['POST'])
def update_report_status(report_no):
    payload = request.get_json(silent=True) or {}
    new_status = payload.get('status')
    allowed_status = {'待处理', '已优化', '已替换', '已忽略'}
    if new_status not in allowed_status:
        return jsonify({'error': '无效状态'}), 400

    updated_report = None
    with ADMIN_LOCK:
        for report in GLOBAL_DATA['admin_store']['reports']:
            if report['report_no'] == report_no:
                report['handling_status'] = new_status
                report['updated_at'] = now_str()
                updated_report = copy.deepcopy(report)
                break
        if updated_report is not None:
            save_admin_store()

    if updated_report is None:
        return jsonify({'error': '未找到报告'}), 404
    return jsonify({'report': updated_report})


@app.route('/api/admin/reports/<report_no>/export', methods=['GET'])
def export_report(report_no):
    report = None
    with ADMIN_LOCK:
        for item in GLOBAL_DATA['admin_store']['reports']:
            if item['report_no'] == report_no:
                report = copy.deepcopy(item)
                break

    if report is None:
        return jsonify({'error': '未找到报告'}), 404

    content = '\n'.join([
        '屏幕图像质量评价报告',
        '------------------------------',
        f"报告编号: {report['report_no']}",
        f"生成时间: {report['created_at']}",
        f"图片名称: {report['image_name']}",
        f"质量评分: {report['score']}",
        f"质量等级: {report['grade']}",
        f"模型: {report['model_id']} ({report['model_kind']})",
        f"感知哈希: {report.get('hash_hex') or '-'}",
        f"耗时(ms): {report['time_ms']}",
        f"判定原因: {report['reason']}",
        f"建议动作: {report['recommendation']}",
        f"处理状态: {report['handling_status']}",
    ])
    response = make_response(content)
    response.headers['Content-Type'] = 'text/plain; charset=utf-8'
    response.headers['Content-Disposition'] = f'attachment; filename={report_no}.txt'
    return response


def load_system() -> None:
    print('--- 正在加载质量评价系统，请稍候... ---')
    for item in MODEL_REGISTRY:
        print(f"  发现模型: {item['id']} ({item['kind']}, {item.get('status')})")
    if DEFAULT_MODEL_ID:
        try:
            _, info = get_predictor(DEFAULT_MODEL_ID)
            print(f"  默认模型已加载: {info['id']} ({info['kind']})")
        except Exception as exc:  # noqa: BLE001
            print(f'  默认模型加载失败: {exc}')
    else:
        print('  未发现可用模型权重')
    load_admin_store()
    print('--- 系统准备就绪 ---')


if __name__ == '__main__':
    load_system()
    app.run(debug=False, port=SERVER_PORT, use_reloader=False, host='0.0.0.0')


