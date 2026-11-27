<template>
  <div class="hash-display">
    <div class="hash-header">
      <span class="hash-type">{{ hashTypeName }}</span>
      <el-button size="small" text @click="copyHash">
        <el-icon><CopyDocument /></el-icon>
        复制
      </el-button>
    </div>

    <div class="hash-value" :class="{ 'is-compact': compact }">
      {{ displayHash }}
    </div>

    <div v-if="showInfo" class="hash-info">
      <span>长度: {{ hashLength }} 位</span>
      <span>生成时间: {{ generateTime }}ms</span>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { CopyDocument } from '@element-plus/icons-vue'
import { ElMessage } from 'element-plus'

const props = defineProps({
  hash: {
    type: String,
    required: true
  },
  type: {
    type: String,
    default: 'phash' // phash, dhash, ahash, deeplab
  },
  generateTime: {
    type: Number,
    default: 0
  },
  showInfo: {
    type: Boolean,
    default: false
  },
  compact: {
    type: Boolean,
    default: false
  }
})

const hashTypeName = computed(() => {
  const names = {
    phash: '感知哈希 (pHash)',
    dhash: '差异哈希 (dHash)',
    ahash: '平均哈希 (aHash)',
    deeplab: '深度哈希 (Deep Hash)'
  }
  return names[props.type] || '哈希'
})

const hashLength = computed(() => props.hash.length * 4)

const displayHash = computed(() => {
  if (props.compact) {
    return props.hash.length > 32
      ? props.hash.slice(0, 32) + '...'
      : props.hash
  }
  // 每4位添加空格
  return props.hash.match(/.{1,4}/g)?.join(' ') || props.hash
})

async function copyHash() {
  try {
    await navigator.clipboard.writeText(props.hash)
    ElMessage.success('哈希值已复制到剪贴板')
  } catch {
    ElMessage.error('复制失败')
  }
}
</script>

<style scoped>
.hash-display {
  background: #f5f7fa;
  border-radius: 8px;
  padding: 16px;
}

.hash-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}

.hash-type {
  font-weight: 600;
  color: #303133;
  font-size: 14px;
}

.hash-value {
  font-family: 'Courier New', monospace;
  font-size: 14px;
  color: #409eff;
  word-break: break-all;
  line-height: 1.6;
  background: #fff;
  padding: 12px;
  border-radius: 4px;
  border: 1px solid #e4e7ed;
}

.hash-value.is-compact {
  font-size: 12px;
  padding: 8px;
}

.hash-info {
  margin-top: 8px;
  display: flex;
  gap: 16px;
  font-size: 12px;
  color: #909399;
}
</style>

