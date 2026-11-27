/**
 * 格式化工具函数
 * 用于数据格式化和转换
 */

/**
 * 格式化日期时间
 * @param {Date|string|number} date - 日期
 * @param {string} format - 格式化模板
 * @returns {string} - 格式化后的日期字符串
 */
export function formatDateTime(date, format = 'YYYY-MM-DD HH:mm:ss') {
  const d = new Date(date)

  const year = d.getFullYear()
  const month = String(d.getMonth() + 1).padStart(2, '0')
  const day = String(d.getDate()).padStart(2, '0')
  const hours = String(d.getHours()).padStart(2, '0')
  const minutes = String(d.getMinutes()).padStart(2, '0')
  const seconds = String(d.getSeconds()).padStart(2, '0')

  return format
    .replace('YYYY', year)
    .replace('MM', month)
    .replace('DD', day)
    .replace('HH', hours)
    .replace('mm', minutes)
    .replace('ss', seconds)
}

/**
 * 格式化相对时间
 * @param {Date|string|number} date - 日期
 * @returns {string} - 相对时间字符串
 */
export function formatRelativeTime(date) {
  const now = Date.now()
  const d = new Date(date).getTime()
  const diff = now - d

  const second = 1000
  const minute = second * 60
  const hour = minute * 60
  const day = hour * 24

  if (diff < minute) {
    return '刚刚'
  } else if (diff < hour) {
    return `${Math.floor(diff / minute)} 分钟前`
  } else if (diff < day) {
    return `${Math.floor(diff / hour)} 小时前`
  } else if (diff < day * 30) {
    return `${Math.floor(diff / day)} 天前`
  } else {
    return formatDateTime(date, 'YYYY-MM-DD')
  }
}

/**
 * 格式化文件大小
 * @param {number} bytes - 字节数
 * @returns {string} - 格式化后的大小
 */
export function formatSize(bytes) {
  if (bytes === 0) return '0 B'

  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  const k = 1024
  const i = Math.floor(Math.log(bytes) / Math.log(k))

  return `${(bytes / Math.pow(k, i)).toFixed(2)} ${units[i]}`
}

/**
 * 格式化哈希值（每4位添加空格）
 * @param {string} hash - 哈希字符串
 * @returns {string} - 格式化后的哈希
 */
export function formatHash(hash) {
  return hash.match(/.{1,4}/g)?.join(' ') || hash
}

/**
 * 格式化质量分数显示
 * @param {number} score - 分数（0-100）
 * @returns {Object} - 包含分数、等级、颜色的对象
 */
export function formatQualityScore(score) {
  let grade, color, description

  if (score >= 80) {
    grade = '优'
    color = '#67C23A' // 绿色
    description = '图像质量极佳'
  } else if (score >= 60) {
    grade = '良'
    color = '#409EFF' // 蓝色
    description = '图像质量良好'
  } else if (score >= 40) {
    grade = '中'
    color = '#E6A23C' // 橙色
    description = '图像质量一般'
  } else {
    grade = '差'
    color = '#F56C6C' // 红色
    description = '图像质量较差'
  }

  return { score, grade, color, description }
}

/**
 * 格式化处理进度
 * @param {number} current - 当前数量
 * @param {number} total - 总数量
 * @returns {string} - 进度百分比
 */
export function formatProgress(current, total) {
  if (total === 0) return '0%'
  return `${Math.round((current / total) * 100)}%`
}

/**
 * 生成唯一ID
 * @returns {string} - 唯一ID
 */
export function generateId() {
  return `${Date.now()}-${Math.random().toString(36).substr(2, 9)}`
}

/**
 * 深拷贝
 * @param {any} obj - 要拷贝的对象
 * @returns {any} - 拷贝后的对象
 */
export function deepClone(obj) {
  if (obj === null || typeof obj !== 'object') return obj
  if (obj instanceof Date) return new Date(obj.getTime())
  if (obj instanceof Array) return obj.map(item => deepClone(item))
  if (obj instanceof Object) {
    const copy = {}
    for (const key in obj) {
      if (obj.hasOwnProperty(key)) {
        copy[key] = deepClone(obj[key])
      }
    }
    return copy
  }
}

/**
 * 防抖函数
 * @param {Function} fn - 要防抖的函数
 * @param {number} delay - 延迟时间（毫秒）
 * @returns {Function} - 防抖后的函数
 */
export function debounce(fn, delay = 300) {
  let timer = null
  return function (...args) {
    if (timer) clearTimeout(timer)
    timer = setTimeout(() => {
      fn.apply(this, args)
    }, delay)
  }
}

/**
 * 节流函数
 * @param {Function} fn - 要节流的函数
 * @param {number} delay - 间隔时间（毫秒）
 * @returns {Function} - 节流后的函数
 */
export function throttle(fn, delay = 300) {
  let last = 0
  return function (...args) {
    const now = Date.now()
    if (now - last >= delay) {
      last = now
      fn.apply(this, args)
    }
  }
}
