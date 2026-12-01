<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { UploadFilled } from '@element-plus/icons-vue'
import { ElMessage } from 'element-plus'
import { analyzeImage, checkServiceStatus } from '@/api/iqaApi'
import { useHistoryStore } from '@/stores/history'

const history = useHistoryStore()
const uploader = ref()
const file = ref(null)
const previewUrl = ref('')
const isEvaluating = ref(false)
const currentResult = ref(null)
const selectedModel = ref('')
const records = computed(() => history.records.slice(0, 20))

onMounted(async () => {
  const status = await checkServiceStatus()
  selectedModel.value = status?.default_model || ''
})
onBeforeUnmount(() => { if (previewUrl.value) URL.revokeObjectURL(previewUrl.value) })

function handleFileChange(uploadFile) {
  const raw = uploadFile.raw
  if (!raw) return
  if (!/\.(jpe?g|png|bmp)$/i.test(raw.name) || !['image/jpeg', 'image/png', 'image/bmp', 'image/x-ms-bmp'].includes(raw.type)) {
    ElMessage.warning('请上传 jpg / jpeg / png / bmp 格式的图片')
    uploader.value?.clearFiles()
    return
  }
  if (raw.size > 20 * 1024 * 1024) {
    ElMessage.warning('单张图片不能超过 20 MB')
    uploader.value?.clearFiles()
    return
  }
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  file.value = raw
  previewUrl.value = URL.createObjectURL(raw)
  currentResult.value = null
}

function handleFileExceed(files) {
  if (isEvaluating.value) return
  uploader.value?.clearFiles()
  uploader.value?.handleStart(files[0])
}

async function startEvaluation() {
  if (!file.value || isEvaluating.value) return
  isEvaluating.value = true
  try {
    const result = await analyzeImage(file.value, undefined, selectedModel.value)
    if (result.success === false) throw new Error(result.error || '评价失败')
    const record = {
      name: result.filename || file.value.name,
      qualityScore: result.score,
      qualityGrade: result.grade,
      hash: result.hash_hex,
      hashBinary: result.hash_binary,
      model: result.model,
      evaluateTime: result.time_ms,
      assessment: result.quality_assessment,
    }
    history.addRecord(record)
    currentResult.value = history.records[0]
    ElMessage.success('评价完成，已保存评价记录')
  } catch (error) {
    ElMessage.error(error.response?.data?.error || error.message || '评价失败，请检查服务连接')
  } finally {
    isEvaluating.value = false
  }
}

function exportRecord(record) {
  const blob = new Blob([JSON.stringify(record, null, 2)], { type: 'application/json;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = `${record.name || '图片'}-评价证据.json`
  link.click()
  URL.revokeObjectURL(url)
}

function formatTime(value) {
  return value ? new Date(value).toLocaleString('zh-CN', { hour12: false }) : '—'
}
</script>

<template>
  <main class="iqa-page">
    <header class="top-bar">
      <h2 class="brand">屏幕图像质量评价系统</h2>
      <router-link class="admin-link" to="/dashboard">进入管理端</router-link>
    </header>

    <section class="hero-card">
      <h1>上传一张截图，得到可执行的质量结论</h1>
      <p>默认使用最优模型配置，自动给出“卓越 / 良好 / 一般 / 较差”判定，并留存可导出的评价证据。</p>
      <div class="chip-list">
        <span v-for="label in ['一键评价', '质量分数', '感知哈希', '证据导出']" :key="label" class="chip">{{ label }}</span>
      </div>
    </section>

    <div class="main-grid">
      <section class="panel upload-panel">
        <header class="panel-header">
          <h2>1. 一键评价</h2>
          <p>上传截图后点击按钮即可得到质量结论</p>
        </header>
        <div class="upload-body">
          <el-upload
            ref="uploader"
            class="upload-shell"
            :auto-upload="false"
            :limit="1"
            :disabled="isEvaluating"
            :on-exceed="handleFileExceed"
            :on-change="handleFileChange"
            :show-file-list="false"
            accept=".jpg,.jpeg,.png,.bmp"
            drag
          >
            <img v-if="previewUrl" :src="previewUrl" alt="待评价截图预览" class="query-preview" />
            <template v-else>
              <el-icon class="upload-icon"><UploadFilled /></el-icon>
              <div class="upload-text">拖拽图片到此 或 <em>点击上传</em></div>
            </template>
          </el-upload>
          <p class="upload-hint">支持 jpg / jpeg / png / bmp，单张不超过 20 MB。</p>
          <p v-if="file" class="file-name">{{ file.name }}</p>
          <el-button class="action-btn" type="primary" :disabled="!file || isEvaluating" :loading="isEvaluating" @click="startEvaluation">
            {{ isEvaluating ? '正在评价…' : '一键评价' }}
          </el-button>
        </div>
      </section>

      <section class="panel result-panel" aria-live="polite" :aria-busy="isEvaluating">
        <header class="panel-header">
          <h2>2. 评价结果</h2>
          <p>给你清晰结论、原因和下一步建议</p>
        </header>
        <div v-if="currentResult" class="result-body">
          <el-alert :title="currentResult.assessment?.title || `质量等级：${currentResult.qualityGrade}`" :type="currentResult.assessment?.alert_type || 'info'" :closable="false" show-icon />
          <div class="result-metrics">
            <div><span>质量分数</span><strong>{{ currentResult.qualityScore }}<small> / 100</small></strong></div>
            <div><span>评价耗时</span><strong>{{ currentResult.evaluateTime }}<small> ms</small></strong></div>
          </div>
          <p v-if="currentResult.assessment?.reason" class="assessment-copy"><b>评价原因</b>{{ currentResult.assessment.reason }}</p>
          <p v-if="currentResult.assessment?.recommendation" class="assessment-copy"><b>下一步建议</b>{{ currentResult.assessment.recommendation }}</p>
          <dl class="result-details">
            <div><dt>图片名称</dt><dd>{{ currentResult.name }}</dd></div>
            <div><dt>感知哈希</dt><dd class="hash-value">{{ currentResult.hash || '—' }}</dd></div>
            <div><dt>评价模型</dt><dd>{{ currentResult.model }}</dd></div>
          </dl>
          <el-button class="export-button" plain @click="exportRecord(currentResult)">导出评价证据</el-button>
        </div>
        <div v-else class="result-empty">
          <el-empty :image-size="160" :description="isEvaluating ? '正在分析截图，请稍候…' : '先上传截图并点击“一键评价”'" />
        </div>
      </section>
    </div>

    <section class="panel history-panel">
      <header class="panel-header">
        <h2>3. 评价留痕（最近 20 条）</h2>
        <p>方便复盘与二次导出</p>
      </header>
      <div class="history-body">
        <el-table v-if="records.length" :data="records" class="history-table">
          <el-table-column prop="name" label="图片名称" min-width="180" show-overflow-tooltip />
          <el-table-column prop="qualityScore" label="质量分数" width="100" />
          <el-table-column prop="qualityGrade" label="质量等级" width="100" />
          <el-table-column label="评价时间" min-width="180"><template #default="{ row }">{{ formatTime(row.uploadTime) }}</template></el-table-column>
          <el-table-column label="操作" width="120"><template #default="{ row }"><el-button link type="primary" @click="exportRecord(row)">导出证据</el-button></template></el-table-column>
        </el-table>
        <p v-else class="history-empty">暂无评价记录，完成首次评价后将在这里保存。</p>
      </div>
    </section>
  </main>
</template>

<style scoped>
.iqa-page {
  --el-color-primary: #409eff;
  --el-color-primary-light-9: #eff7ff;
  min-height: 100vh;
  padding: 22px max(24px, calc((100% - 1200px) / 2)) 48px;
  background: linear-gradient(120deg, #f2f7ff 0%, #f0faf8 100%);
  color: #17202e;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
  box-sizing: border-box;
}
.top-bar { display: flex; align-items: center; justify-content: space-between; margin-bottom: 16px; min-height: 32px; }
.brand { margin: 0; font-size: 20px; font-weight: 700; }
.admin-link { padding: 5px 15px; border: 1px solid #d5d7da; border-radius: 20px; font-size: 13px; color: #858b94; background: #f7f8f8; text-decoration: none; transition: background .2s; }
.admin-link:hover { color: #409eff; background: white; }
.hero-card { padding: 21px 20px 18px; margin-bottom: 18px; border: 1px solid #e5eaef; border-radius: 18px; background: linear-gradient(105deg, #fff 0%, #f8fbff 55%, #f1fff7 100%); box-shadow: 0 10px 30px #263c5010; }
.hero-card h1 { margin: 0 0 6px; font-size: 28px; font-weight: 750; line-height: 1.4; letter-spacing: -.6px; }
.hero-card > p { margin: 0; color: #7a8593; font-size: 13px; line-height: 1.7; }
.chip-list { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
.chip { border: 1px solid #e7eef8; border-radius: 20px; background: #f8fbff; color: #305cbb; padding: 3px 10px; font-size: 12px; line-height: 1.4; font-weight: 600; }
.main-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 2.06fr); gap: 20px; align-items: start; }
.panel { overflow: hidden; border: 1px solid #edf0f3; border-radius: 18px; background: #fff; box-shadow: 0 12px 30px #263c5010; }
.panel-header { padding: 17px 19px 15px; border-bottom: 1px solid #eef0f3; }
.panel-header h2 { margin: 0; font-size: 16px; line-height: 1.5; font-weight: 650; }
.panel-header p { margin: 2px 0 0; color: #89919d; font-size: 12px; line-height: 1.6; }
.upload-body { padding: 20px 19px; }
.upload-shell :deep(.el-upload) { display: block; width: 100%; }
.upload-shell :deep(.el-upload-dragger) { height: 185px; padding: 24px 12px; display: flex; flex-direction: column; align-items: center; justify-content: center; border: 1px dashed #cfdcec; border-radius: 13px; background: #f8fbff; }
.upload-shell :deep(.el-upload-dragger:hover) { border-color: #409eff; background: #f2f8ff; }
.upload-icon { font-size: 60px; color: #a7aaaf; margin-bottom: 18px; }
.upload-text { font-size: 13px; color: #828994; }
.upload-text em { color: #63a5e4; font-style: normal; }
.query-preview { width: 100%; height: 150px; object-fit: contain; }
.upload-hint { margin: 7px 0 20px; font-size: 12px; line-height: 1.6; color: #7b818b; }
.file-name { font-size: 12px; color: #68758b; overflow-wrap: anywhere; margin: -10px 0 12px; }
.action-btn { width: 100%; height: 32px; border-radius: 20px; font-size: 13px; background: #409eff; border-color: #409eff; }
.action-btn:hover { background: #66b1ff; border-color: #66b1ff; }
.action-btn.is-disabled, .action-btn.is-disabled:hover { color: #fff; background: #a1ceff; border-color: #a1ceff; }
.result-empty { min-height: 378px; display: flex; align-items: center; justify-content: center; }
.result-empty :deep(.el-empty) { padding: 35px 0; }
.result-empty :deep(.el-empty__description p) { color: #999da5; font-size: 13px; }
.result-body { padding: 20px; min-height: 378px; box-sizing: border-box; }
.result-metrics { display: flex; gap: 48px; margin: 22px 0; }
.result-metrics span { display: block; font-size: 12px; color: #89919d; margin-bottom: 5px; }
.result-metrics strong { font-size: 30px; color: #245a9c; }
.result-metrics small { font-size: 13px; font-weight: 400; color: #89919d; }
.assessment-copy { font-size: 13px; line-height: 1.8; color: #68758b; margin: 12px 0; }
.assessment-copy b { display: block; color: #273449; font-weight: 600; }
.result-details { font-size: 12px; margin: 18px 0; }
.result-details > div { display: flex; gap: 15px; margin-top: 8px; }
.result-details dt { color: #89919d; flex: 0 0 60px; }
.result-details dd { margin: 0; overflow-wrap: anywhere; min-width: 0; }
.hash-value { font-family: ui-monospace, monospace; }
.export-button { border-radius: 18px; color: #409eff; }
.history-panel { margin-top: 16px; }
.history-panel .panel-header { border-bottom: none; padding-bottom: 8px; }
.history-body { padding: 0 19px 19px; overflow-x: auto; }
.history-empty { color: #a1a6af; font-size: 13px; padding: 22px 0; text-align: center; }
@media (min-width: 1400px) { .iqa-page { padding-top: 28px; } }
@media (max-width: 1100px) and (min-width: 701px) {
  .iqa-page { padding: 16px max(24px, calc((100% - 880px) / 2)) 36px; }
  .top-bar { min-height: 24px; margin-bottom: 10px; }
  .brand { font-size: 16px; }
  .admin-link { font-size: 11px; padding: 4px 13px; }
  .hero-card { padding: 14px; margin-bottom: 12px; border-radius: 14px; }
  .hero-card h1 { font-size: 22px; margin-bottom: 4px; }
  .hero-card > p { font-size: 10px; }
  .chip-list { margin-top: 10px; gap: 6px; }
  .chip { font-size: 10px; padding: 2px 8px; }
  .main-grid { gap: 15px; }
  .panel { border-radius: 14px; }
  .panel-header { padding: 12px 14px; }
  .panel-header h2 { font-size: 13px; }
  .panel-header p { font-size: 10px; }
  .upload-body { padding: 14px; }
  .upload-shell :deep(.el-upload-dragger) { height: 136px; }
  .upload-icon { font-size: 46px; margin-bottom: 14px; }
  .upload-text { font-size: 11px; }
  .upload-hint { font-size: 10px; margin: 5px 0 15px; }
  .action-btn { height: 24px; font-size: 11px; }
  .result-empty { min-height: 277px; }
  .history-panel { margin-top: 12px; }
}
@media (max-width: 700px) {
  .iqa-page { padding: 16px 16px 32px; }
  .brand { font-size: 16px; }
  .admin-link { font-size: 11px; padding: 5px 10px; }
  .hero-card { padding: 18px; }
  .hero-card h1 { font-size: 23px; }
  .hero-card > p { font-size: 12px; }
  .main-grid { grid-template-columns: minmax(0, 1fr); gap: 16px; }
  .result-empty { min-height: 280px; }
  .result-metrics { gap: 24px; }
  .result-metrics strong { font-size: 25px; }
}
</style>
