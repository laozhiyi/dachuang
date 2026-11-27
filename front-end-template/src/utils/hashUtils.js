/**
 * 哈希计算工具函数
 * 实现pHash、dHash、aHash等哈希算法
 */

/**
 * 计算感知哈希（pHash）
 * 基于DCT变换的哈希算法
 * @param {ImageData} imageData - 图像数据
 * @returns {string} - 64位十六进制哈希字符串
 */
export function computePHash(imageData) {
  // 1. 缩小尺寸：转换为灰度并缩小到指定尺寸
  const size = 32
  const hashSize = 8
  const gray = toGrayscale(imageData, size, size)

  // 2. 计算DCT变换
  const dct = dct2D(gray, size)

  // 3. 提取左上角 8x8 低频块（二维 DCT 是行优先展开）
  const dctLowFreq = []
  for (let u = 0; u < hashSize; u++) {
    for (let v = 0; v < hashSize; v++) {
      dctLowFreq.push(dct[u * size + v])
    }
  }

  // 4. 计算中位数，排除 DC 分量
  const values = dctLowFreq.slice(1).sort((a, b) => a - b)
  const median = values[Math.floor(values.length / 2)]

  // 5. 生成哈希
  let hash = ''
  for (const value of dctLowFreq) {
    hash += value > median ? '1' : '0'
  }

  return hexHash(hash)
}

/**
 * 计算差异哈希（dHash）
 * 基于相邻像素差异的哈希算法
 * @param {ImageData} imageData - 图像数据
 * @returns {string} - 64位十六进制哈希字符串
 */
export function computeDHash(imageData) {
  const width = 9
  const height = 8
  const gray = toGrayscale(imageData, width, height)

  let hash = ''
  for (let i = 0; i < height; i++) {
    for (let j = 0; j < width - 1; j++) {
      const left = gray[i * width + j]
      const right = gray[i * width + j + 1]
      hash += left > right ? '1' : '0'
    }
  }

  return hexHash(hash)
}

/**
 * 计算平均哈希（aHash）
 * 基于像素均值比较的哈希算法
 * @param {ImageData} imageData - 图像数据
 * @returns {string} - 64位十六进制哈希字符串
 */
export function computeAHash(imageData) {
  const size = 8
  const gray = toGrayscale(imageData, size, size)

  // 计算平均值
  const avg = gray.reduce((a, b) => a + b, 0) / gray.length

  // 生成哈希
  let hash = ''
  for (const pixel of gray) {
    hash += pixel > avg ? '1' : '0'
  }

  return hexHash(hash)
}

/**
 * 计算汉明距离
 * @param {string} hash1 - 哈希字符串1
 * @param {string} hash2 - 哈希字符串2
 * @returns {number} - 汉明距离
 */
export function hammingDistance(hash1, hash2) {
  const bits1 = hexToBinary(hash1)
  const bits2 = hexToBinary(hash2)
  const len = Math.min(bits1.length, bits2.length)
  let distance = 0

  for (let i = 0; i < len; i++) {
    if (bits1[i] !== bits2[i]) distance++
  }

  return distance
}

function hexToBinary(hash) {
  let binary = ''
  for (const char of hash) {
    binary += parseInt(char, 16).toString(2).padStart(4, '0')
  }
  return binary
}

/**
 * 将图像转换为灰度数组
 */
function toGrayscale(imageData, width, height) {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')

  // 缩放图像
  const tempCanvas = document.createElement('canvas')
  tempCanvas.width = imageData.width
  tempCanvas.height = imageData.height
  const tempCtx = tempCanvas.getContext('2d')
  tempCtx.putImageData(imageData, 0, 0)

  ctx.drawImage(tempCanvas, 0, 0, width, height)

  const data = ctx.getImageData(0, 0, width, height).data
  const gray = []

  for (let i = 0; i < data.length; i += 4) {
    gray.push(Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]))
  }

  return gray
}

/**
 * 二维DCT变换
 */
function dct2D(matrix, size) {
  const result = []
  const cosTable = []

  for (let i = 0; i < size; i++) {
    cosTable[i] = []
    for (let j = 0; j < size; j++) {
      cosTable[i][j] = Math.cos((2 * i + 1) * j * Math.PI / (2 * size))
    }
  }

  for (let u = 0; u < size; u++) {
    for (let v = 0; v < size; v++) {
      let sum = 0
      for (let x = 0; x < size; x++) {
        for (let y = 0; y < size; y++) {
          sum += matrix[x * size + y] * cosTable[x][u] * cosTable[y][v]
        }
      }
      result.push(sum)
    }
  }

  return result
}

/**
 * 将二进制字符串转换为十六进制字符串
 */
function hexHash(binaryHash) {
  let hex = ''
  for (let i = 0; i < binaryHash.length; i += 4) {
    const chunk = binaryHash.slice(i, i + 4)
    hex += parseInt(chunk, 2).toString(16)
  }
  return hex
}

/**
 * 计算所有类型的哈希
 * @param {ImageData} imageData - 图像数据
 * @returns {Object} - 包含所有哈希类型的对象
 */
export function computeAllHashes(imageData) {
  return {
    phash: computePHash(imageData),
    dhash: computeDHash(imageData),
    ahash: computeAHash(imageData),
    deeplab: '' // 深度哈希必须由 /api/analyze 返回
  }
}
