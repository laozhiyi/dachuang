/**
 * Mock接口配置
 * 使用Mock.js模拟后端API接口
 */
import Mock from 'mockjs'

// 配置Mock.js全局设置
Mock.setup({
  timeout: 300
})

// 登录接口Mock
Mock.mock(/\/api\/student\/auth\/login/, 'post', {
  code: 200,
  message: '登录成功',
  data: {
    token: '@string("lower", 32)',
    userInfo: {
      id: '@increment',
      username: '@cname',
      email: '@email',
      avatar: '@image("100x100")'
    }
  }
})

// 图像哈希生成接口Mock
Mock.mock(/\/api\/hash\/generate/, 'post', {
  code: 200,
  message: '生成成功',
  data: {
    imageId: '@increment',
    hashes: {
      phash: '@string("number", 16)',
      dhash: '@string("number", 16)',
      ahash: '@string("number", 16)',
      deeplab: '@string("number", 64)'
    },
    generateTime: '@integer(50, 200)'
  }
})

// 图像质量评估接口Mock
Mock.mock(/\/api\/quality\/evaluate/, 'post', {
  code: 200,
  message: '评估成功',
  data: {
    imageId: '@increment',
    qualityScore: '@integer(60, 100)',
    qualityGrade: '@pick(["优", "良", "中"])',
    confidence: '@float(0.8, 1, 2, 2)',
    details: {
      textureClarity: '@integer(60, 100)',
      colorFidelity: '@integer(60, 100)',
      contrast: '@integer(60, 100)',
      noiseLevel: '@integer(0, 30)'
    },
    evaluateTime: '@integer(100, 500)'
  }
})

// 批量处理接口Mock
Mock.mock(/\/api\/batch\/process/, 'post', {
  code: 200,
  message: '处理成功',
  data: {
    batchId: '@increment',
    totalCount: '@integer(1, 100)',
    processedCount: '@integer(1, 100)',
    successCount: '@integer(1, 100)',
    failedCount: '@integer(0, 10)',
    progress: '@integer(0, 100)',
    results: []
  }
})

// 历史记录查询接口Mock
Mock.mock(/\/api\/results\/list/, 'get', {
  code: 200,
  message: '查询成功',
  'data|10': [{
    id: '@increment',
    imageName: '@string("lower", 10).@string("lower", 3)',
    uploadTime: '@datetime',
    hashType: '@pick(["phash", "dhash", "ahash", "deeplab"])',
    qualityScore: '@integer(60, 100)',
    status: '@pick(["completed", "pending", "failed"])'
  }]
})

export default Mock
