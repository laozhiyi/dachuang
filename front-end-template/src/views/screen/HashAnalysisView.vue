<template>
  <div class="hash-analysis-view">
    <div class="page-header">
      <h2 class="page-title">哈希分析</h2>
      <p class="page-desc">上传图像并生成多种哈希指纹，支持哈希可视化和相似度对比</p>
    </div>

    <el-row :gutter="20">
      <!-- 左侧：图像上传和预览 -->
      <el-col :span="12">
        <el-card class="upload-card">
          <template #header>
            <span>图像上传</span>
          </template>
          <ImageUploader
            ref="uploaderRef"
            @change="handleImageChange"
          />
        </el-card>

        <el-card v-if="currentImage" class="preview-card">
          <template #header>
            <span>图像预览</span>
          </template>
          <ImagePreview
            :src="currentImage.preview"
            :width="currentImage.info?.width"
            :height="currentImage.info?.height"
            :size="currentImage.info?.size"
            :show-info="true"
          />
        </el-card>
      </el-col>

      <!-- 右侧：哈希生成和展示 -->
      <el-col :span="12">
        <el-card class="model-card">
          <template #header>
            <span>选择模型</span>
          </template>
          <ModelSelector
            :models="modelStore.availableModels"
            :selected-model="modelStore.selectedModel"
            :model-status="modelStore.modelStatus"
            :loading-progress="modelStore.loadingProgress"
            @select="handleModelSelect"
            @load="handleModelLoad"
          />
        </el-card>

        <el-card class="generate-card">
          <template #header>
            <span>哈希生成</span>
          </template>
          <div class="generate-actions">
            <el-button
              type="primary"
              :disabled="!currentImage || isGenerating"
              :loading="isGenerating"
              @click="generateHashes"
            >
              生成所有哈希
            </el-button>
            <el-select v-model="selectedHashType" placeholder="选择哈希类型" style="width: 150px">
              <el-option label="全部" value="all" />
              <el-option label="pHash" value="phash" />
              <el-option label="dHash" value="dhash" />
              <el-option label="aHash" value="ahash" />
              <el-option label="Deep Hash" value="deeplab" />
            </el-select>
          </div>
        </el-card>

        <!-- 哈希结果展示 -->
        <el-card v-if="hashResults && Object.keys(hashResults).length > 0" class="results-card">
          <template #header>
            <span>哈希结果</span>
            <el-button type="primary" link @click="copyAllHashes">复制全部</el-button>
          </template>

          <div class="hash-list">
            <HashDisplay
              v-for="(hash, type) in hashResults"
              :key="type"
              :hash="hash"
              :type="type"
              :show-info="true"
              :generate-time="generateTime"
              class="hash-item"
            />
          </div>
        </el-card>

        <!-- 哈希可视化 -->
        <el-card v-if="selectedHashType !== 'all' && selectedHash" class="viz-card">
          <template #header>
            <span>哈希可视化</span>
          </template>
          <HashVisualization
            :hash="selectedHash"
            :compare-hash="compareHash"
          />

          <div v-if="compareHash" class="compare-controls">
            <el-upload
              :auto-upload="false"
              :show-file-list="false"
              :on-change="handleCompareImage"
            >
              <el-button>上传对比图像</el-button>
            </el-upload>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { ElMessage } from 'element-plus'
import { useModelStore } from '@/stores/model'
import ImageUploader from '@/components/ImageUploader.vue'
import ImagePreview from '@/components/ImagePreview.vue'
import ModelSelector from '@/components/ModelSelector.vue'
import HashDisplay from '@/components/HashDisplay.vue'
import HashVisualization from '@/components/HashVisualization.vue'
import { computeAllHashes, hammingDistance } from '@/utils/hashUtils'
import { analyzeImage } from '@/api/iqaApi'

const modelStore = useModelStore()
modelStore.loadAvailableModels().catch(() => {})

const uploaderRef = ref(null)
const currentImage = ref(null)
const selectedHashType = ref('all')
const hashResults = ref({})
const isGenerating = ref(false)
const generateTime = ref(0)
const compareImage = ref(null)
const compareHash = ref('')

const selectedHash = computed(() => {
  if (selectedHashType.value === 'all') return ''
  return hashResults.value[selectedHashType.value] || ''
})

function handleImageChange(files) {
  if (files.length > 0) {
    const latestFile = files[files.length - 1]
    currentImage.value = {
      preview: latestFile.preview,
      file: latestFile,
      info: {
        name: latestFile.name,
        size: latestFile.size
      }
    }
  }
}

function handleModelSelect(modelId) {
  modelStore.selectModel(modelId)
}

function handleModelLoad() {
  modelStore.loadModel()
}

async function generateHashes() {
  if (!currentImage.value) {
    ElMessage.warning('请先上传图像')
    return
  }

  isGenerating.value = true
  const startTime = Date.now()

  try {
    // 加载图像并获取ImageData
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.src = currentImage.value.preview

    await new Promise((resolve, reject) => {
      img.onload = resolve
      img.onerror = reject
    })

    const canvas = document.createElement('canvas')
    canvas.width = img.width
    canvas.height = img.height
    const ctx = canvas.getContext('2d')
    ctx.drawImage(img, 0, 0)

    const imageData = ctx.getImageData(0, 0, img.width, img.height)

    // 传统哈希在浏览器本地计算；深度哈希必须由后端模型返回。
    const localHashes = computeAllHashes(imageData)
    const sourceFile = currentImage.value.file?.raw || currentImage.value.file
    const backendResult = await analyzeImage(
      sourceFile,
      null,
      modelStore.selectedModel || undefined
    )
    if (!backendResult.success || !backendResult.hash_hex) {
      throw new Error(backendResult.error || '后端未返回深度哈希')
    }
    hashResults.value = {
      ...localHashes,
      deeplab: backendResult.hash_hex
    }
    generateTime.value = Date.now() - startTime

    ElMessage.success(`哈希生成完成，深度哈希 ${backendResult.hash_bits} bit`)
  } catch (error) {
    ElMessage.error('哈希生成失败: ' + error.message)
  } finally {
    isGenerating.value = false
  }
}

function handleCompareImage(file) {
  const reader = new FileReader()
  reader.onload = async (e) => {
    const img = new Image()
    img.src = e.target.result
    await new Promise(resolve => img.onload = resolve)

    const canvas = document.createElement('canvas')
    canvas.width = img.width
    canvas.height = img.height
    const ctx = canvas.getContext('2d')
    ctx.drawImage(img, 0, 0)

    const imageData = ctx.getImageData(0, 0, img.width, img.height)
    const hashes = computeAllHashes(imageData)
    const sourceFile = file.raw || file
    try {
      const backendResult = await analyzeImage(sourceFile, null, modelStore.selectedModel || undefined)
      if (backendResult.success) hashes.deeplab = backendResult.hash_hex
    } catch (error) {
      ElMessage.warning('深度哈希生成失败，仅显示传统哈希')
    }
    compareHash.value = hashes[selectedHashType.value] || ''
  }
  reader.readAsDataURL(file.raw || file)
}

async function copyAllHashes() {
  const text = Object.entries(hashResults.value)
    .map(([type, hash]) => `${type}: ${hash}`)
    .join('\n')

  try {
    await navigator.clipboard.writeText(text)
    ElMessage.success('已复制所有哈希值')
  } catch {
    ElMessage.error('复制失败')
  }
}
</script>

<style scoped>
.hash-analysis-view {
  padding: 20px;
}

.page-header {
  margin-bottom: 24px;
}

.page-title {
  font-size: 24px;
  font-weight: 600;
  color: #303133;
  margin: 0 0 8px 0;
}

.page-desc {
  font-size: 14px;
  color: #909399;
  margin: 0;
}

.upload-card,
.preview-card,
.model-card,
.generate-card,
.results-card,
.viz-card {
  margin-bottom: 16px;
}

.generate-actions {
  display: flex;
  gap: 12px;
  align-items: center;
}

.hash-list {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.compare-controls {
  margin-top: 16px;
  padding-top: 16px;
  border-top: 1px solid #e4e7ed;
}
</style>

