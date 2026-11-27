<template>
  <div class="image-preview" :class="{ 'fullscreen': isFullscreen }">
    <div class="preview-container" @click="toggleFullscreen">
      <img v-if="src" :src="src" :alt="alt" class="preview-image" />
      <div v-else class="preview-placeholder">
        <el-icon><Picture /></el-icon>
        <span>暂无预览</span>
      </div>
    </div>

    <div v-if="showInfo" class="preview-info">
      <slot name="info">
        <span v-if="width && height">{{ width }} × {{ height }}</span>
        <span v-if="size">{{ formatSize(size) }}</span>
      </slot>
    </div>

    <div v-if="isFullscreen" class="fullscreen-actions">
      <el-button circle @click.stop="rotate(-90)"><el-icon><RefreshLeft /></el-icon></el-button>
      <el-button circle @click.stop="rotate(90)"><el-icon><RefreshRight /></el-icon></el-button>
      <el-button circle @click.stop="toggleFullscreen"><el-icon><Close /></el-icon></el-button>
    </div>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { Picture, RefreshLeft, RefreshRight, Close } from '@element-plus/icons-vue'

const props = defineProps({
  src: String,
  alt: {
    type: String,
    default: '图像预览'
  },
  width: Number,
  height: Number,
  size: Number,
  showInfo: {
    type: Boolean,
    default: false
  }
})

const isFullscreen = ref(false)
const rotation = ref(0)

const rotationStyle = computed(() => ({
  transform: `rotate(${rotation.value}deg)`,
  transition: 'transform 0.3s'
}))

function toggleFullscreen() {
  isFullscreen.value = !isFullscreen.value
  if (!isFullscreen.value) {
    rotation.value = 0
  }
}

function rotate(degree) {
  rotation.value += degree
}

function formatSize(bytes) {
  if (bytes < 1024) return bytes + ' B'
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(2) + ' KB'
  return (bytes / 1024 / 1024).toFixed(2) + ' MB'
}
</script>

<style scoped>
.image-preview {
  position: relative;
}

.preview-container {
  width: 100%;
  min-height: 200px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #f5f7fa;
  border-radius: 8px;
  overflow: hidden;
  cursor: pointer;
}

.preview-image {
  max-width: 100%;
  max-height: 400px;
  object-fit: contain;
}

.preview-placeholder {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  color: #909399;
}

.preview-placeholder .el-icon {
  font-size: 48px;
}

.preview-info {
  margin-top: 8px;
  padding: 8px 12px;
  background: #f5f7fa;
  border-radius: 4px;
  font-size: 12px;
  color: #606266;
  display: flex;
  justify-content: space-between;
}

.image-preview.fullscreen {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  z-index: 9999;
  background: rgba(0, 0, 0, 0.9);
  display: flex;
  align-items: center;
  justify-content: center;
}

.image-preview.fullscreen .preview-container {
  background: transparent;
  max-width: 90vw;
  max-height: 90vh;
}

.image-preview.fullscreen .preview-image {
  max-height: 85vh;
}

.fullscreen-actions {
  position: fixed;
  bottom: 40px;
  left: 50%;
  transform: translateX(-50%);
  display: flex;
  gap: 12px;
}
</style>
