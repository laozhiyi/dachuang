import axios from 'axios'

const BASE_URL = '/api'

const iqaApi = axios.create({
  baseURL: BASE_URL,
  timeout: 120000
})

export async function checkServiceStatus() {
  try {
    const res = await axios.get(`${BASE_URL}/health`, { timeout: 5000 })
    return res.data
  } catch {
    return null
  }
}

export async function getServerInfo() {
  const res = await iqaApi.get('/info')
  return res.data
}

export async function getModelList() {
  const res = await iqaApi.get('/models')
  return res.data
}

export async function analyzeImage(file, onUploadProgress, modelId) {
  const formData = new FormData()
  formData.append('file', file)
  if (modelId) formData.append('model', modelId)
  const res = await iqaApi.post('/analyze', formData, { onUploadProgress })
  return res.data
}

export async function analyzeBatch(files, onUploadProgress, modelId) {
  const formData = new FormData()
  files.forEach(file => formData.append('files', file))
  if (modelId) formData.append('model', modelId)
  const res = await iqaApi.post('/analyze/batch', formData, {
    onUploadProgress,
    timeout: 300000
  })
  return res.data
}

export async function compareHashes(hashA, hashB) {
  const res = await iqaApi.post('/hash/compare', {
    hash_a: hashA,
    hash_b: hashB
  })
  return res.data
}

// Backward-compatible aliases.
export const predictImage = analyzeImage
export const predictBatch = analyzeBatch

export default {
  checkServiceStatus,
  getServerInfo,
  getModelList,
  analyzeImage,
  analyzeBatch,
  compareHashes,
  predictImage,
  predictBatch
}
