<template>
  <div class="batch-process-view">
    <div class="page-header">
      <h2 class="page-title">批量处理</h2>
      <p class="page-desc">批量导入图像，一键生成哈希或进行质量评估，支持结果导出</p>
    </div>

    <el-row :gutter="20">
      <!-- 左侧：文件导入和配置 -->
      <el-col :span="12">
        <el-card class="upload-card">
          <template #header>
            <span>批量导入图像</span>
          </template>
          <ImageUploader
            ref="uploaderRef"
            :max-files="100"
            :drag-text="'拖拽多个图像到此处上传'"
            @change="handleFilesChange"
          />
        </el-card>

        <el-card class="config-card">
          <template #header>
            <span>处理配置</span>
          </template>
          <el-form label-width="100px">
            <el-form-item label="处理模式">
              <el-radio-group v-model="processMode">
                <el-radio value="hash">仅生成哈希</el-radio>
                <el-radio value="quality">仅质量评估</el-radio>
                <el-radio value="all">全部处理</el-radio>
              </el-radio-group>
            </el-form-item>
            <el-form-item label="输出格式">
              <el-checkbox-group v-model="exportFormats">
                <el-checkbox value="csv">CSV</el-checkbox>
                <el-checkbox value="json">JSON</el-checkbox>
              </el-checkbox-group>
            </el-form-item>
            <el-form-item label="并发数量">
              <el-input-number
                v-model="concurrency"
                :min="1"
                :max="10"
              />
            </el-form-item>
          </el-form>
        </el-card>

        <el-card class="actions-card">
          <el-button
            type="primary"
            size="large"
            :disabled="!fileList.length || isProcessing"
            :loading="isProcessing"
            @click="startProcessing"
          >
            {{ isProcessing ? '处理中...' : '开始批量处理' }}
          </el-button>
          <el-button size="large" @click="clearAll" :disabled="isProcessing">
            清空全部
          </el-button>
        </el-card>
      </el-col>

      <!-- 右侧：处理进度和结果 -->
      <el-col :span="12">
        <el-card class="progress-card">
          <template #header>
            <span>处理进度</span>
            <span class="progress-text">
              {{ processedCount }} / {{ totalCount }} ({{ progressPercent }}%)
            </span>
          </template>
          <el-progress
            :percentage="progressPercent"
            :status="progressStatus"
            :stroke-width="12"
          />

          <div class="file-queue">
            <div
              v-for="(item, index) in queue"
              :key="index"
              class="queue-item"
              :class="{
                'is-pending': item.status === 'pending',
                'is-processing': item.status === 'processing',
                'is-completed': item.status === 'completed',
                'is-failed': item.status === 'failed'
              }"
            >
              <div class="item-info">
                <el-icon v-if="item.status === 'pending'" class="status-icon"><Clock /></el-icon>
                <el-icon v-else-if="item.status === 'processing'" class="status-icon is-loading"><Loading /></el-icon>
                <el-icon v-else-if="item.status === 'completed'" class="status-icon success"><CircleCheck /></el-icon>
                <el-icon v-else class="status-icon error"><CircleClose /></el-icon>
                <span class="item-name">{{ item.name }}</span>
              </div>
              <div class="item-result">
                <template v-if="item.result">
                  <span v-if="item.result.hash" class="result-hash">
                    Hash: {{ item.result.hash?.slice(0, 8) }}...
                  </span>
                  <el-tag v-if="item.result.score" size="small" :type="getScoreType(item.result.score)">
                    {{ item.result.score }}分
                  </el-tag>
                </template>
              </div>
            </div>
          </div>
        </el-card>

        <el-card v-if="completedResults.length > 0" class="export-card">
          <template #header>
            <span>结果导出</span>
          </template>
          <div class="export-stats">
            <el-statistic title="处理成功" :value="successCount" />
            <el-statistic title="处理失败" :value="failedCount" />
          </div>

          <div class="export-actions">
            <el-button
              v-if="exportFormats.includes('csv')"
              type="primary"
              @click="exportCSV"
            >
              <el-icon><Download /></el-icon>
              导出 CSV
            </el-button>
            <el-button
              v-if="exportFormats.includes('json')"
              type="primary"
              @click="exportJSON"
            >
              <el-icon><Download /></el-icon>
              导出 JSON
            </el-button>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { ElMessage } from 'element-plus'
import { Clock, Loading, CircleCheck, CircleClose, Download } from '@element-plus/icons-vue'
import ImageUploader from '@/components/ImageUploader.vue'
import { analyzeImage } from '@/api/iqaApi'
import { useHistoryStore } from '@/stores/history'
import { useModelStore } from '@/stores/model'

const uploaderRef = ref(null)
const historyStore = useHistoryStore()
const modelStore = useModelStore()
modelStore.loadAvailableModels().catch(() => {})
const fileList = ref([])
const processMode = ref('all')
const exportFormats = ref(['csv', 'json'])
const concurrency = ref(4)
const isProcessing = ref(false)
const queue = ref([])

const totalCount = computed(() => queue.value.length)
const processedCount = computed(() => queue.value.filter(q => q.status !== 'pending').length)
const progressPercent = computed(() => totalCount.value > 0 ? Math.round((processedCount.value / totalCount.value) * 100) : 0)
const completedResults = computed(() => queue.value.filter(q => q.status === 'completed'))
const successCount = computed(() => completedResults.value.length)
const failedCount = computed(() => queue.value.filter(q => q.status === 'failed').length)
const progressStatus = computed(() => {
  if (progressPercent.value === 100) return 'success'
  if (isProcessing.value) return 'warning'
  return ''
})

function handleFilesChange(files) {
  fileList.value = files
  queue.value = files.map(file => ({
    name: file.name,
    size: file.size,
    status: 'pending',
    result: null
  }))
}

function getScoreType(score) {
  if (score >= 80) return 'success'
  if (score >= 60) return ''
  if (score >= 40) return 'warning'
  return 'danger'
}

async function startProcessing() {
  if (queue.value.length === 0) {
    ElMessage.warning('请先导入图像文件')
    return
  }

  isProcessing.value = true

  for (let i = 0; i < queue.value.length; i++) {
    const item = queue.value[i]
    item.status = 'processing'

    try {
      const result = await processImage(item.name, fileList.value[i])
      item.result = result
      item.status = 'completed'
    } catch (error) {
      console.error(`处理失败: ${item.name}`, error)
      item.status = 'failed'
    }
  }

  isProcessing.value = false
  ElMessage.success('批量处理完成')
}

async function processImage(name, file) {
  const rawFile = file?.raw || file
  if (!rawFile) throw new Error('无法读取文件对象')
  const res = await analyzeImage(rawFile, null, modelStore.selectedModel || undefined)
  if (!res.success) throw new Error(res.error || '后端评估失败')
  const result = {
    hash: res.hash_hex,
    hashBits: res.hash_bits,
    score: res.score,
    grade: res.grade,
    model: res.model,
    evaluateTime: Math.round(res.time * 1000)
  }
  historyStore.addRecord({
    imageName: name,
    hashType: 'screenhash',
    hash: result.hash,
    qualityScore: result.score,
    qualityGrade: result.grade,
    model: result.model,
    evaluateTime: result.evaluateTime
  })
  return result
}


function clearAll() {
  fileList.value = []
  queue.value = []
  uploaderRef.value?.clearFiles()
}

function exportCSV() {
  const headers = ['文件名', '哈希值', '质量分数', '质量等级']
  const rows = completedResults.value.map(item => [
    item.name,
    item.result?.hash || '',
    item.result?.score || '',
    item.result?.grade || ''
  ])

  const csv = [headers.join(','), ...rows.map(r => r.join(','))].join('\n')
  downloadFile(csv, `batch-results-${Date.now()}.csv`, 'text/csv')
  ElMessage.success('CSV导出成功')
}

function exportJSON() {
  const data = completedResults.value.map(item => ({
    name: item.name,
    hash: item.result?.hash,
    score: item.result?.score,
    grade: item.result?.grade
  }))

  downloadFile(JSON.stringify(data, null, 2), `batch-results-${Date.now()}.json`, 'application/json')
  ElMessage.success('JSON导出成功')
}

function downloadFile(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}
</script>

<style scoped>
.batch-process-view {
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
.config-card,
.actions-card,
.progress-card,
.export-card {
  margin-bottom: 16px;
}

.progress-text {
  font-size: 14px;
  color: #606266;
}

.file-queue {
  margin-top: 16px;
  max-height: 400px;
  overflow-y: auto;
}

.queue-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 10px 12px;
  background: #f5f7fa;
  border-radius: 6px;
  margin-bottom: 8px;
  border-left: 3px solid #909399;
}

.queue-item.is-processing {
  background: #ecf5ff;
  border-left-color: #409eff;
}

.queue-item.is-completed {
  background: #f0f9eb;
  border-left-color: #67c23a;
}

.queue-item.is-failed {
  background: #fef0f0;
  border-left-color: #f56c6c;
}

.item-info {
  display: flex;
  align-items: center;
  gap: 8px;
}

.status-icon {
  font-size: 16px;
}

.status-icon.success {
  color: #67c23a;
}

.status-icon.error {
  color: #f56c6c;
}

.status-icon.is-loading {
  animation: rotating 1s linear infinite;
}

.item-name {
  font-size: 13px;
  color: #303133;
}

.item-result {
  display: flex;
  align-items: center;
  gap: 12px;
}

.result-hash {
  font-size: 12px;
  color: #909399;
  font-family: monospace;
}

.export-stats {
  display: flex;
  gap: 40px;
  margin-bottom: 16px;
}

.export-actions {
  display: flex;
  gap: 12px;
}

@keyframes rotating {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}
</style>
