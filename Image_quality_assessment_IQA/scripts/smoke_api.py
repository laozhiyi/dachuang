# -*- coding: utf-8 -*-
"""Smoke-test the Flask backend API with real model registry and sample image."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import app

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT.parent / 'front-end-template' / 'public' / 'sample-images' / 'SCI01_1_1.bmp'


def main():
    client = app.test_client()
    print('health', client.get('/api/health').get_json())

    models = client.get('/api/models').get_json()
    print('models', [(m['id'], m['kind'], m['status']) for m in models['models']])

    for model in models['models']:
        with SAMPLE.open('rb') as handle:
            response = client.post(
                '/api/analyze',
                data={
                    'file': (handle, SAMPLE.name),
                    'model': model['id'],
                },
                content_type='multipart/form-data',
            )
        payload = response.get_json()
        print(model['id'], response.status_code, payload)
        if payload.get('hash_hex'):
            checked = client.post('/api/hash/compare', json={
                'hash_a': payload['hash_hex'],
                'hash_b': payload['hash_hex'],
            })
            print('  compare', checked.status_code, checked.get_json())

    with SAMPLE.open('rb') as first, SAMPLE.open('rb') as second:
        batch = client.post(
            '/api/analyze/batch',
            data={
                'files': [(first, SAMPLE.name), (second, 'copy.bmp')],
                'model': 'screenhash_smoke',
            },
            content_type='multipart/form-data',
        )
    print('batch', batch.status_code, (batch.get_json() or {}).get('total'))

    dashboard = client.get('/api/admin/dashboard').get_json()
    print('dashboard stats', dashboard.get('stats'))


if __name__ == '__main__':
    main()