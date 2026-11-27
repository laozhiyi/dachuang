<template>
  <div class="model-selector">
    <div class="selector-header">
      <span class="selector-title">选择哈希模型</span>
      <el-tag v-if="modelStatus !== 'idle'" :type="statusType" size="small">
        {{ statusText }}
      </el-tag>
    </div>

    <div class="model-list">
      <div
        v-for="model in models"
        :key="model.id"
        class="model-item"
        :class="{ 'is-active': model.id === selectedModel }"
        @click="selectModel(model.id)"
      >
        <div class="model-icon">
          <el-icon v-if="model.type === 'deep'"><Cpu /></el-icon>
          <el-icon v-else><Operation /></el-icon>
        </div>
        <div class="model-info">
          <span class="model-name">{{ model.name }}</span>
          <span class="model-desc">{{ model.description }}</span>
        </div>
        <div v-if="model.id === selectedModel" class="model-check">
          <el-icon><Check /></el-icon>
        </div>
      </div>
    </div>

    <div v-if="showConfig" class="model-config">
      <div class="config-item">
        <span class="config-label">哈希位数</span>
        <el-slider
          v-model="config.hashSize"
          :min="32"
          :max="128"
          :step="32"
          :show-tooltip="false"
        />
        <span class="config-value">{{ config.hashSize }} 位</span>
      </div>
      <div class="config-item">
        <span class="config-label">置信度</span>
        <el-slider
          v-model="config.confidence"
          :min="0.8"
          :max="1"
          :step="0.05"
          :show-tooltip="false"
        />
        <span class="config-value">{{ (config.confidence * 100).toFixed(0) }}%</span>
      </div>
    </div>

    <div v-if="showLoadButton" class="model-actions">
      <el-button
        type="primary"
        :loading="isLoading"
        :disabled="isModelReady"
        @click="loadModel"
      >
        {{ isModelReady ? '模型已就绪' : '加载模型' }}
      </el-button>
      <el-progress
        v-if="isLoading"
        :percentage="loadingProgress"
        :stroke-width="6"
        :show-text="false"
      />
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { Cpu, Operation, Check } from '@element-plus/icons-vue'

const props = defineProps({
  models: {
    type: Array,
    default: () => []
  },
  selectedModel: {
    type: String,
    default: ''
  },
  modelStatus: {
    type: String,
    default: 'idle' // idle, loading, ready, error
  },
  loadingProgress: {
    type: Number,
    default: 0
  },
  showConfig: {
    type: Boolean,
    default: false
  },
  showLoadButton: {
    type: Boolean,
    default: true
  },
  config: {
    type: Object,
    default: () => ({ hashSize: 64, confidence: 0.95 })
  }
})

const emit = defineEmits(['select', 'load', 'update:config'])

const isLoading = computed(() => props.modelStatus === 'loading')
const isModelReady = computed(() => props.modelStatus === 'ready')

const statusType = computed(() => {
  const types = { idle: 'info', loading: 'warning', ready: 'success', error: 'danger' }
  return types[props.modelStatus] || 'info'
})

const statusText = computed(() => {
  const texts = { idle: '未加载', loading: '加载中...', ready: '已就绪', error: '加载失败' }
  return texts[props.modelStatus] || ''
})

function selectModel(modelId) {
  emit('select', modelId)
}

function loadModel() {
  emit('load')
}

function updateConfig(key, value) {
  emit('update:config', { ...props.config, [key]: value })
}
</script>

<style scoped>
.model-selector {
  background: #fff;
  border-radius: 8px;
  padding: 16px;
}

.selector-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 16px;
}

.selector-title {
  font-weight: 600;
  color: #303133;
  font-size: 14px;
}

.model-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.model-item {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 12px;
  border: 1px solid #e4e7ed;
  border-radius: 8px;
  cursor: pointer;
  transition: all 0.3s;
}

.model-item:hover {
  border-color: #409eff;
  background: #ecf5ff;
}

.model-item.is-active {
  border-color: #409eff;
  background: #ecf5ff;
}

.model-icon {
  width: 40px;
  height: 40px;
  background: #f5f7fa;
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 20px;
  color: #409eff;
}

.model-info {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.model-name {
  font-size: 14px;
  font-weight: 500;
  color: #303133;
}

.model-desc {
  font-size: 12px;
  color: #909399;
}

.model-check {
  width: 24px;
  height: 24px;
  background: #409eff;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #fff;
  font-size: 14px;
}

.model-config {
  margin-top: 20px;
  padding-top: 16px;
  border-top: 1px solid #e4e7ed;
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.config-item {
  display: grid;
  grid-template-columns: 80px 1fr 60px;
  align-items: center;
  gap: 12px;
}

.config-label {
  font-size: 13px;
  color: #606266;
}

.config-value {
  font-size: 13px;
  color: #303133;
  text-align: right;
}

.model-actions {
  margin-top: 16px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
</style>
