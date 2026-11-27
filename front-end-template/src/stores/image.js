/**
 * 图像状态管理Store
 * 用于管理上传的图像、哈希结果和质量评估结果
 */
import { defineStore } from 'pinia'
import { ref, computed } from 'vue'

export const useImageStore = defineStore('image', () => {
  // 图像列表
  const images = ref([])

  // 当前选中的图像
  const currentImage = ref(null)

  // 哈希结果列表
  const hashResults = ref({})

  // 质量评估结果
  const qualityResults = ref(null)

  // 批量处理进度
  const batchProgress = ref(0)

  // 计算属性
  const imageCount = computed(() => images.value.length)
  const hasImages = computed(() => images.value.length > 0)

  // 添加图像
  function addImage(imageData) {
    images.value.push(imageData)
    if (!currentImage.value) {
      currentImage.value = imageData
    }
  }

  // 移除图像
  function removeImage(index) {
    images.value.splice(index, 1)
    if (currentImage.value === images.value[index]) {
      currentImage.value = images.value[0] || null
    }
  }

  // 设置当前图像
  function setCurrentImage(imageData) {
    currentImage.value = imageData
  }

  // 保存哈希结果
  function setHashResult(imageId, hashType, hashValue) {
    if (!hashResults.value[imageId]) {
      hashResults.value[imageId] = {}
    }
    hashResults.value[imageId][hashType] = hashValue
  }

  // 保存质量评估结果
  function setQualityResult(imageId, result) {
    qualityResults.value = { imageId, ...result }
  }

  // 清除所有数据
  function clearAll() {
    images.value = []
    currentImage.value = null
    hashResults.value = {}
    qualityResults.value = null
    batchProgress.value = 0
  }

  return {
    // 状态
    images,
    currentImage,
    hashResults,
    qualityResults,
    batchProgress,

    // 计算属性
    imageCount,
    hasImages,

    // 方法
    addImage,
    removeImage,
    setCurrentImage,
    setHashResult,
    setQualityResult,
    clearAll
  }
})
