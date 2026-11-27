<template>
  <div class="image-uploader">
    <el-upload
      ref="uploaderRef"
      class="upload-area"
      :class="{ 'is-dragover': isDragover }"
      drag
      :auto-upload="false"
      :show-file-list="false"
      :accept="acceptTypes"
      :on-change="handleFileChange"
      :on-drop="handleDrop"
      :on-dragover="handleDragOver"
      :on-dragleave="handleDragLeave"
    >
      <div class="upload-content">
        <el-icon class="upload-icon"><Plus /></el-icon>
        <div class="upload-text">
          <span class="upload-main">{{ dragText }}</span>
          <span class="upload-hint">{{ hintText }}</span>
        </div>
      </div>
    </el-upload>

    <!-- 文件列表 -->
    <div v-if="fileList.length > 0" class="file-list">
      <div v-for="(file, index) in fileList" :key="index" class="file-item">
        <div class="file-preview">
          <img :src="file.preview" alt="预览" />
        </div>
        <div class="file-info">
          <span class="file-name">{{ file.name }}</span>
          <span class="file-size">{{ formatSize(file.size) }}</span>
        </div>
        <el-icon class="file-remove" @click="removeFile(index)"><Close /></el-icon>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { Plus, Close } from '@element-plus/icons-vue'
import { ElMessage } from 'element-plus'

const props = defineProps({
  acceptTypes: {
    type: String,
    default: '.jpg,.jpeg,.png,.bmp'
  },
  maxFiles: {
    type: Number,
    default: 10
  },
  maxSize: {
    type: Number,
    default: 10 * 1024 * 1024 // 10MB
  },
  dragText: {
    type: String,
    default: '拖拽图像到此处上传'
  },
  hintText: {
    type: String,
    default: '支持 JPG、PNG、BMP 格式，单个文件不超过 10MB'
  }
})

const emit = defineEmits(['change'])

const uploaderRef = ref(null)
const isDragover = ref(false)
const fileList = ref([])

function handleDragOver() {
  isDragover.value = true
}

function handleDragLeave() {
  isDragover.value = false
}

function handleDrop(e) {
  isDragover.value = false
  const files = Array.from(e.dataTransfer.files)
  addFiles(files)
}

function handleFileChange(file) {
  const files = [file.raw]
  addFiles(files)
}

function addFiles(files) {
  const validFiles = files.filter(file => {
    // 检查文件类型
    const isImage = file.type.startsWith('image/')
    if (!isImage) {
      ElMessage.warning(`${file.name} 不是图像文件`)
      return false
    }

    // 检查文件大小
    if (file.size > props.maxSize) {
      ElMessage.warning(`${file.name} 文件过大（最大 ${props.maxSize / 1024 / 1024}MB）`)
      return false
    }

    // 检查文件数量
    if (fileList.value.length >= props.maxFiles) {
      ElMessage.warning(`最多只能上传 ${props.maxFiles} 个文件`)
      return false
    }

    return true
  })

  // 生成预览
  validFiles.forEach(file => {
    const reader = new FileReader()
    reader.onload = (e) => {
      fileList.value.push({
        ...file,
        preview: e.target.result
      })
      emit('change', fileList.value)
    }
    reader.readAsDataURL(file)
  })
}

function removeFile(index) {
  fileList.value.splice(index, 1)
  emit('change', fileList.value)
}

function clearFiles() {
  fileList.value = []
  emit('change', fileList.value)
}

function formatSize(bytes) {
  if (bytes < 1024) return bytes + ' B'
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(2) + ' KB'
  return (bytes / 1024 / 1024).toFixed(2) + ' MB'
}

defineExpose({ clearFiles, fileList })
</script>

<style scoped>
.image-uploader {
  width: 100%;
}

.upload-area {
  width: 100%;
}

.upload-area :deep(.el-upload) {
  width: 100%;
}

.upload-area :deep(.el-upload-dragger) {
  width: 100%;
  height: 180px;
  display: flex;
  align-items: center;
  justify-content: center;
  border: 2px dashed #dcdfe6;
  border-radius: 8px;
  background: #fafafa;
  transition: all 0.3s;
}

.upload-area :deep(.el-upload-dragger:hover),
.upload-area.is-dragover :deep(.el-upload-dragger) {
  border-color: #409eff;
  background: #ecf5ff;
}

.upload-content {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
}

.upload-icon {
  font-size: 48px;
  color: #909399;
}

.upload-text {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
}

.upload-main {
  font-size: 16px;
  color: #606266;
  font-weight: 500;
}

.upload-hint {
  font-size: 12px;
  color: #909399;
}

.file-list {
  margin-top: 16px;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
  gap: 12px;
}

.file-item {
  position: relative;
  background: #fff;
  border: 1px solid #e4e7ed;
  border-radius: 6px;
  overflow: hidden;
}

.file-preview {
  width: 100%;
  height: 100px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #f5f7fa;
}

.file-preview img {
  max-width: 100%;
  max-height: 100%;
  object-fit: cover;
}

.file-info {
  padding: 8px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.file-name {
  font-size: 12px;
  color: #303133;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.file-size {
  font-size: 11px;
  color: #909399;
}

.file-remove {
  position: absolute;
  top: 4px;
  right: 4px;
  width: 20px;
  height: 20px;
  background: rgba(0, 0, 0, 0.5);
  border-radius: 50%;
  color: #fff;
  font-size: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  opacity: 0;
  transition: opacity 0.3s;
}

.file-item:hover .file-remove {
  opacity: 1;
}
</style>
