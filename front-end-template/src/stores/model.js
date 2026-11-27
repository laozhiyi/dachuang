/**
 * 模型状态管理Store
 * 用于管理深度学习模型的选择、加载状态和配置
 */
import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import { getModelList } from '@/api/iqaApi'

export const useModelStore = defineStore('model', () => {
  // 可用模型列表来自后端真实注册表
  const availableModels = ref([])

  // 当前选中的模型
  const selectedModel = ref('')

  // 模型加载状态
  const modelStatus = ref('idle') // idle, loading, ready, error

  // 模型加载进度
  const loadingProgress = ref(0)

  // 模型权重文件路径
  const modelWeightsPath = ref('')

  // 模型配置
  const modelConfig = ref({
    hashSize: 64,
    confidence: 0.95,
    batchSize: 8
  })

  // 计算属性
  const currentModelInfo = computed(() => {
    return availableModels.value.find(m => m.id === selectedModel.value)
  })

  const isModelReady = computed(() => modelStatus.value === 'ready')

  const isLoading = computed(() => modelStatus.value === 'loading')

  // 选择模型
  function selectModel(modelId) {
    selectedModel.value = modelId
    modelStatus.value = 'idle'
  }

  async function loadAvailableModels() {
    try {
      const data = await getModelList()
      availableModels.value = (data.models || []).map(model => ({
        id: model.id,
        name: model.name,
        backendKind: model.kind,
        type: model.kind === 'screenhash' ? 'deep' : 'traditional',
        description: `${model.size_mb} MB · ${model.status}`
      }))
      if (!selectedModel.value && availableModels.value.length) {
        selectedModel.value = data.default_model || availableModels.value[0].id
      }
      modelStatus.value = 'ready'
      return availableModels.value
    } catch (error) {
      modelStatus.value = 'error'
      throw error
    }
  }

  // 兼容旧调用：后端模型按需加载，前端只刷新注册表。
  async function loadModel(weightsPath) {
    modelStatus.value = 'loading'
    loadingProgress.value = 0
    modelWeightsPath.value = weightsPath || ''
    try {
      loadingProgress.value = 50
      await loadAvailableModels()
      loadingProgress.value = 100
      modelStatus.value = 'ready'
    } catch (error) {
      modelStatus.value = 'error'
      throw error
    }
  }

  // 卸载模型
  function unloadModel() {
    modelStatus.value = 'idle'
    loadingProgress.value = 0
    modelWeightsPath.value = ''
  }

  // 更新模型配置
  function updateConfig(config) {
    modelConfig.value = { ...modelConfig.value, ...config }
  }

  return {
    // 状态
    availableModels,
    selectedModel,
    modelStatus,
    loadingProgress,
    modelWeightsPath,
    modelConfig,

    // 计算属性
    currentModelInfo,
    isModelReady,
    isLoading,

    // 方法
    selectModel,
    loadAvailableModels,
    loadModel,
    unloadModel,
    updateConfig
  }
})
