<template>
  <div class="batch-processor">
    <div class="processor-header">
      <span class="header-title">批量处理</span>
      <span class="header-stats">
        {{ processedCount }} / {{ totalCount }} ({{ progressPercent }}%)
      </span>
    </div>

    <el-progress
      :percentage="progressPercent"
      :status="progressStatus"
      :stroke-width="10"
    />

    <div class="processor-content">
      <div class="file-queue">
        <div
          v-for="(item, index) in queue"
          :key="index"
          class="queue-item"
          :class="{ 'is-active': item.status === 'processing', 'is-done': item.status === 'completed', 'is-error': item.status === 'failed' }"
        >
          <div class="item-info">
            <el-icon v-if="item.status === 'pending'"><Clock /></el-icon>
            <el-icon v-else-if="item.status === 'processing'" class="is-loading"><Loading /></el-icon>
            <el-icon v-else-if="item.status === 'completed'"><CircleCheck /></el-icon>
            <el-icon v-else><CircleClose /></el-icon>
            <span class="item-name">{{ item.name }}</span>
          </div>
          <span v-if="item.status === 'processing'" class="item-progress">处理中...</span>
          <span v-else-if="item.status === 'completed'" class="item-result">{{ item.score }}分</span>
        </div>
      </div>
    </div>

    <div class="processor-actions">
      <el-button @click="clearQueue" :disabled="processedCount > 0">清空队列</el-button>
      <el-button type="primary" @click="startProcess" :loading="isProcessing" :disabled="queue.length === 0">
        {{ isProcessing ? '处理中...' : '开始处理' }}
      </el-button>
    </div>

    <div v-if="completedResults.length > 0" class="result-export">
      <el-button @click="exportCSV">
        <el-icon><Download /></el-icon>
        导出CSV
      </el-button>
      <el-button @click="exportJSON">
        <el-icon><Download /></el-icon>
        导出JSON
      </el-button>
    </div>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { Clock, Loading, CircleCheck, CircleClose, Download } from '@element-plus/icons-vue'

const props = defineProps({
  files: {
    type: Array,
    default: () => []
  }
})

const emit = defineEmits(['process', 'export'])

const isProcessing = ref(false)
const queue = ref([])
const processedCount = computed(() => queue.value.filter(f => f.status !== 'pending').length)
const totalCount = computed(() => queue.value.length)
const progressPercent = computed(() => totalCount.value > 0 ? Math.round((processedCount.value / totalCount.value) * 100) : 0)
const completedResults = computed(() => queue.value.filter(f => f.status === 'completed'))
const progressStatus = computed(() => {
  if (progressPercent.value === 100) return 'success'
  if (isProcessing.value) return 'warning'
  return ''
})

function startProcess() {
  isProcessing.value = true
  queue.value.forEach(item => {
    item.status = 'pending'
  })
  emit('process', queue.value)
}

function updateItemStatus(index, status, score) {
  if (queue.value[index]) {
    queue.value[index].status = status
    if (score !== undefined) {
      queue.value[index].score = score
    }
  }

  // 检查是否全部完成
  if (queue.value.every(item => item.status === 'completed' || item.status === 'failed')) {
    isProcessing.value = false
  }
}

function clearQueue() {
  queue.value = []
}

function exportCSV() {
  emit('export', { format: 'csv', results: completedResults.value })
}

function exportJSON() {
  emit('export', { format: 'json', results: completedResults.value })
}

// 更新队列
function updateQueue(files) {
  queue.value = files.map(file => ({
    name: file.name,
    size: file.size,
    status: 'pending',
    score: null
  }))
}

defineExpose({ updateItemStatus, updateQueue })
</script>

<style scoped>
.batch-processor {
  background: #fff;
  border-radius: 8px;
  padding: 16px;
}

.processor-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}

.header-title {
  font-weight: 600;
  color: #303133;
}

.header-stats {
  font-size: 14px;
  color: #606266;
}

.processor-content {
  margin: 16px 0;
  max-height: 300px;
  overflow-y: auto;
}

.file-queue {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.queue-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 8px 12px;
  background: #f5f7fa;
  border-radius: 4px;
  border-left: 3px solid #909399;
}

.queue-item.is-active {
  background: #ecf5ff;
  border-left-color: #409eff;
}

.queue-item.is-done {
  background: #f0f9eb;
  border-left-color: #67c23a;
}

.queue-item.is-error {
  background: #fef0f0;
  border-left-color: #f56c6c;
}

.item-info {
  display: flex;
  align-items: center;
  gap: 8px;
}

.item-name {
  font-size: 13px;
  color: #303133;
}

.item-progress {
  font-size: 12px;
  color: #409eff;
}

.item-result {
  font-size: 12px;
  color: #67c23a;
  font-weight: 600;
}

.processor-actions {
  display: flex;
  justify-content: flex-end;
  gap: 12px;
  margin-top: 16px;
}

.result-export {
  margin-top: 16px;
  padding-top: 16px;
  border-top: 1px solid #e4e7ed;
  display: flex;
  gap: 12px;
}

.is-loading {
  animation: rotating 2s linear infinite;
}

@keyframes rotating {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}
</style>
