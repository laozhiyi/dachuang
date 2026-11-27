/**
 * 腾讯元器API配置Store
 * 用于管理用户的API密钥和应用ID配置
 * 通过后端代理转发请求到腾讯混元API
 * 遵循SOLID原则的单一职责原则
 */
import { defineStore } from 'pinia'
import { ref, computed } from 'vue'

export const useYuanqiStore = defineStore('yuanqi', () => {
  // 腾讯混元API官方地址
  const API_BASE_URL = 'https://open.hunyuan.tencent.com/openapi/v1/agent/chat/completions'
  
  // 后端代理接口地址
  const PROXY_URL = import.meta.env.VITE_API_PROXY_URL || '/api/yuanqi/chat'
  const CONFIG_URL = import.meta.env.VITE_API_PROXY_URL || '/api/yuanqi/config'

  // 从localStorage中获取保存的配置 - 使用新变量名避免冲突
  const apiAppKey = ref(localStorage.getItem('yuanqi_app_key') || '')
  const apiAppId = ref(localStorage.getItem('yuanqi_app_id') || '')

  // 计算属性：判断是否已配置
  const isConfigured = computed(() => {
    return !!(apiAppKey.value && apiAppId.value)
  })

  /**
   * 保存API配置（同时保存到本地和后端）
   * @param {string} key - API密钥 (app_key)
   * @param {string} id - 应用ID (assistant_id)
   */
  async function saveConfig(key, id) {
    // 去除首尾空格
    const trimmedKey = key.trim()
    const trimmedId = id.trim()

    apiAppKey.value = trimmedKey
    apiAppId.value = trimmedId

    // 持久化到localStorage
    localStorage.setItem('yuanqi_app_key', trimmedKey)
    localStorage.setItem('yuanqi_app_id', trimmedId)

    // 同步到后端代理 - 统一字段名
    try {
      const response = await fetch(CONFIG_URL, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          app_key: trimmedKey,
          assistant_id: trimmedId
        })
      })

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}))
        throw new Error(errorData.error || '配置保存失败')
      }

      console.log('[智法通] 配置已同步到后端')
    } catch (error) {
      console.warn('[智法通] 配置同步到后端失败:', error)
    }
  }

  /**
   * 清除API配置
   */
  function clearConfig() {
    apiAppKey.value = ''
    apiAppId.value = ''
    localStorage.removeItem('yuanqi_app_key')
    localStorage.removeItem('yuanqi_app_id')
  }

  /**
   * 发送消息到腾讯元器API（支持流式响应）
   * 通过后端代理转发请求，解决跨域问题和认证管理
   * 
   * @param {string} userId - 用户ID
   * @param {Array} messages - 消息列表
   * @param {Function} onChunk - 流式数据回调函数
   * @param {Function} onComplete - 完成回调
   * @param {Function} onError - 错误回调
   */
  async function sendMessage(userId, messages, onChunk, onComplete, onError) {
    // 检查是否已配置
    if (!isConfigured.value) {
      onError('请先配置API密钥')
      return
    }

    try {
      // 构建请求体
      const requestBody = {
        user_id: userId || 'user_' + Date.now(),
        stream: true,
        messages: messages.map(msg => ({
          role: msg.role === 'assistant' ? 'assistant' : 'user',
          content: msg.content
        }))
      }

      console.log('[智法通] 发送请求到后端代理')
      console.log('[智法通] 请求体:', JSON.stringify(requestBody, null, 2))

      // 使用fetch通过后端代理发送请求
      const response = await fetch(PROXY_URL, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(requestBody)
      })

      console.log('[智法通] 后端响应状态:', response.status)

      // 检查响应状态
      if (!response.ok) {
        let errorMessage = `请求失败: ${response.status}`
        
        try {
          const errorData = await response.json()
          console.error('[智法通] 错误响应数据:', errorData)
          errorMessage = errorData.error || errorData.message || errorMessage
        } catch (e) {
          console.error('[智法通] 解析错误响应失败:', e)
        }
        
        throw new Error(errorMessage)
      }

      // 处理流式响应（SSE格式）
      const reader = response.body.getReader()
      const decoder = new TextDecoder('utf-8')
      let fullContent = ''

      // 持续读取流数据
      while (true) {
        const { done, value } = await reader.read()

        if (done) {
          // 流结束
          onComplete(fullContent)
          break
        }

        // 解码数据
        const chunk = decoder.decode(value, { stream: true })
        // 按行处理数据
        const lines = chunk.split('\n')

        for (const line of lines) {
          if (line.trim() === '') continue
          if (line.trim() === 'data: [DONE]') continue

          // 解析SSE数据格式
          if (line.startsWith('data: ')) {
            try {
              const data = JSON.parse(line.slice(6))
              console.log('[智法通] 收到数据块:', data)
              
              // 提取文本内容
              let content = ''
              
              // 格式1: data.content
              if (data.content) {
                content = typeof data.content === 'string' 
                  ? data.content 
                  : data.content.text || ''
              }
              
              // 格式2: data.text
              if (!content && data.text) {
                content = data.text
              }
              
              if (content) {
                fullContent += content
                onChunk(content)
              }
            } catch (e) {
              // 忽略解析错误，继续处理下一行
              console.warn('[智法通] 解析SSE数据失败:', e)
            }
          }
        }
      }
    } catch (error) {
      console.error('[智法通] API调用失败:', error)
      onError(error.message || 'API调用失败，请检查网络和配置')
    }
  }

  /**
   * 非流式发送消息（兼容模式）
   * @param {string} userId - 用户ID
   * @param {Array} messages - 消息列表
   */
  async function sendMessageSync(userId, messages) {
    if (!isConfigured.value) {
      throw new Error('请先配置API密钥')
    }

    const response = await fetch(PROXY_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        user_id: userId || 'user_' + Date.now(),
        stream: false,
        messages: messages.map(msg => ({
          role: msg.role,
          content: msg.content
        }))
      })
    })

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}))
      throw new Error(errorData.error || errorData.message || `请求失败: ${response.status}`)
    }

    const data = await response.json()
    return data.content
  }

  return {
    // 配置状态
    appKey: apiAppKey,
    appId: apiAppId,
    isConfigured,

    // 配置方法
    saveConfig,
    clearConfig,

    // API调用方法
    sendMessage,
    sendMessageSync,

    // 常量
    API_BASE_URL,
    PROXY_URL
  }
})