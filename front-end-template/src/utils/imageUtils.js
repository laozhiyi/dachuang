/**
 * 图像处理工具函数
 * 用于图像加载、转换、预览等操作
 */

/**
 * 从文件加载图像并返回ImageData
 * @param {File} file - 图像文件
 * @returns {Promise<{imageData: ImageData, url: string, info: Object}>}
 */
export function loadImage(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()

    reader.onload = (e) => {
      const url = e.target.result
      const img = new Image()

      img.onload = () => {
        // 创建Canvas获取ImageData
        const canvas = document.createElement('canvas')
        canvas.width = img.width
        canvas.height = img.height
        const ctx = canvas.getContext('2d')
        ctx.drawImage(img, 0, 0)

        const imageData = ctx.getImageData(0, 0, img.width, img.height)

        resolve({
          imageData,
          url,
          info: {
            name: file.name,
            size: file.size,
            width: img.width,
            height: img.height,
            type: file.type
          }
        })
      }

      img.onerror = reject
      img.src = url
    }

    reader.onerror = reject
    reader.readAsDataURL(file)
  })
}

/**
 * 验证图像文件
 * @param {File} file - 图像文件
 * @returns {Object} - 验证结果
 */
export function validateImageFile(file) {
  const validTypes = ['image/jpeg', 'image/png', 'image/bmp', 'image/jpg']
  const maxSize = 10 * 1024 * 1024 // 10MB

  if (!validTypes.includes(file.type)) {
    return {
      valid: false,
      message: '不支持的文件格式，支持 JPG、PNG、BMP'
    }
  }

  if (file.size > maxSize) {
    return {
      valid: false,
      message: '文件大小超过限制（最大10MB）'
    }
  }

  return { valid: true, message: '验证通过' }
}

/**
 * 格式化文件大小
 * @param {number} bytes - 字节数
 * @returns {string} - 格式化后的大小字符串
 */
export function formatFileSize(bytes) {
  if (bytes === 0) return '0 B'

  const units = ['B', 'KB', 'MB', 'GB']
  const k = 1024
  const i = Math.floor(Math.log(bytes) / Math.log(k))

  return `${(bytes / Math.pow(k, i)).toFixed(2)} ${units[i]}`
}

/**
 * 创建缩略图
 * @param {string} url - 图像URL
 * @param {number} maxWidth - 最大宽度
 * @param {number} maxHeight - 最大高度
 * @returns {Promise<string>} - 缩略图URL
 */
export function createThumbnail(url, maxWidth = 200, maxHeight = 200) {
  return new Promise((resolve) => {
    const img = new Image()
    img.onload = () => {
      const canvas = document.createElement('canvas')
      let { width, height } = img

      // 计算缩放比例
      if (width > maxWidth || height > maxHeight) {
        const ratio = Math.min(maxWidth / width, maxHeight / height)
        width *= ratio
        height *= ratio
      }

      canvas.width = width
      canvas.height = height

      const ctx = canvas.getContext('2d')
      ctx.drawImage(img, 0, 0, width, height)

      resolve(canvas.toDataURL('image/jpeg', 0.8))
    }
    img.src = url
  })
}

/**
 * 将ImageData转换为灰度
 * @param {ImageData} imageData - 图像数据
 * @returns {Uint8ClampedArray} - 灰度数据
 */
export function toGrayscale(imageData) {
  const data = imageData.data
  const gray = new Uint8ClampedArray(data.length / 4)

  for (let i = 0; i < data.length; i += 4) {
    gray[i / 4] = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2])
  }

  return gray
}

/**
 * 获取图像基本信息
 * @param {File} file - 图像文件
 * @returns {Promise<Object>} - 图像信息
 */
export async function getImageInfo(file) {
  const img = new Image()
  img.src = URL.createObjectURL(file)

  return new Promise((resolve) => {
    img.onload = () => {
      resolve({
        name: file.name,
        size: file.size,
        width: img.naturalWidth,
        height: img.naturalHeight,
        type: file.type,
        aspectRatio: img.naturalWidth / img.naturalHeight
      })
    }
  })
}
