<template>
  <div class="hash-visualization">
    <div class="viz-header">
      <span class="viz-title">哈希指纹可视化</span>
      <div class="viz-controls">
        <el-radio-group v-model="viewMode" size="small">
          <el-radio-button value="grid">网格</el-radio-button>
          <el-radio-button value="heatmap">热力图</el-radio-button>
          <el-radio-button value="bars">柱状图</el-radio-button>
        </el-radio-group>
      </div>
    </div>

    <div ref="canvasRef" class="viz-canvas">
      <!-- 网格视图 -->
      <div v-if="viewMode === 'grid'" class="viz-grid">
        <div
          v-for="(bit, index) in binaryHash"
          :key="index"
          class="grid-cell"
          :class="{ 'is-on': bit === '1' }"
          :title="`第${index + 1}位: ${bit}`"
        ></div>
      </div>

      <!-- 热力图视图 -->
      <div v-else-if="viewMode === 'heatmap'" class="viz-heatmap" ref="heatmapRef">
        <canvas ref="heatmapCanvas"></canvas>
      </div>

      <!-- 柱状图视图 -->
      <div v-else class="viz-bars">
        <div
          v-for="(value, index) in hashChunks"
          :key="index"
          class="bar-item"
        >
          <div class="bar-fill" :style="{ height: (parseInt(value, 16) / 15 * 100) + '%' }"></div>
          <span class="bar-value">{{ value }}</span>
        </div>
      </div>
    </div>

    <div class="viz-legend">
      <div class="legend-item">
        <span class="legend-dot is-on"></span>
        <span>1 (亮)</span>
      </div>
      <div class="legend-item">
        <span class="legend-dot is-off"></span>
        <span>0 (暗)</span>
      </div>
      <div class="legend-stats">
        <span>相似位数: {{ onCount }} / {{ totalBits }}</span>
        <span>比例: {{ similarityPercent }}%</span>
      </div>
    </div>

    <!-- 对比视图 -->
    <div v-if="compareHash" class="viz-compare">
      <div class="compare-header">
        <span>哈希对比</span>
        <span class="hamming-distance">汉明距离: {{ hammingDistance }}</span>
      </div>
      <div class="compare-grid">
        <div
          v-for="(bit, index) in binaryHash"
          :key="index"
          class="grid-cell compare-cell"
          :class="{ 'is-on': bit === '1', 'is-diff': compareHash && bit !== compareBinaryHash[index] }"
        ></div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, watch, onMounted, nextTick } from 'vue'

const props = defineProps({
  hash: {
    type: String,
    required: true
  },
  compareHash: {
    type: String,
    default: ''
  }
})

const viewMode = ref('grid')
const canvasRef = ref(null)
const heatmapCanvas = ref(null)
const heatmapRef = ref(null)

const totalBits = computed(() => props.hash.length * 4)

const binaryHash = computed(() => {
  let binary = ''
  for (const char of props.hash) {
    binary += parseInt(char, 16).toString(2).padStart(4, '0')
  }
  return binary
})

const onCount = computed(() => {
  return binaryHash.value.split('').filter(b => b === '1').length
})

const similarityPercent = computed(() => {
  return Math.round((onCount.value / binaryHash.value.length) * 100)
})

const hashChunks = computed(() => {
  return props.hash.match(/.{1,4}/g) || []
})

const compareBinaryHash = computed(() => {
  if (!props.compareHash) return ''
  let binary = ''
  for (const char of props.compareHash) {
    binary += parseInt(char, 16).toString(2).padStart(4, '0')
  }
  return binary
})

const hammingDistance = computed(() => {
  if (!props.compareHash) return 0
  let distance = 0
  for (let i = 0; i < binaryHash.value.length && i < compareBinaryHash.value.length; i++) {
    if (binaryHash.value[i] !== compareBinaryHash.value[i]) {
      distance++
    }
  }
  return distance
})

function drawHeatmap() {
  nextTick(() => {
    const canvas = heatmapCanvas.value
    if (!canvas) return

    const ctx = canvas.getContext('2d')
    const size = Math.ceil(Math.sqrt(totalBits.value))
    const cellSize = Math.min(6, Math.floor(canvas.width / size))

    canvas.width = size * cellSize
    canvas.height = size * cellSize

    ctx.fillStyle = '#f5f7fa'
    ctx.fillRect(0, 0, canvas.width, canvas.height)

    const bits = binaryHash.value.split('')
    for (let i = 0; i < bits.length; i++) {
      const x = (i % size) * cellSize
      const y = Math.floor(i / size) * cellSize
      ctx.fillStyle = bits[i] === '1' ? '#409eff' : '#e4e7ed'
      ctx.fillRect(x, y, cellSize - 1, cellSize - 1)
    }
  })
}

watch(viewMode, (mode) => {
  if (mode === 'heatmap') {
    drawHeatmap()
  }
})

onMounted(() => {
  if (viewMode.value === 'heatmap') {
    drawHeatmap()
  }
})
</script>

<style scoped>
.hash-visualization {
  background: #fff;
  border-radius: 8px;
  padding: 16px;
}

.viz-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 16px;
}

.viz-title {
  font-weight: 600;
  color: #303133;
}

.viz-canvas {
  min-height: 200px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.viz-grid {
  display: grid;
  grid-template-columns: repeat(16, 1fr);
  gap: 2px;
}

.grid-cell {
  width: 100%;
  aspect-ratio: 1;
  background: #e4e7ed;
  border-radius: 2px;
  transition: all 0.2s;
}

.grid-cell.is-on {
  background: #409eff;
}

.grid-cell:hover {
  transform: scale(1.2);
  z-index: 1;
}

.viz-heatmap {
  width: 100%;
  display: flex;
  justify-content: center;
}

.viz-heatmap canvas {
  border: 1px solid #e4e7ed;
  border-radius: 4px;
}

.viz-bars {
  display: flex;
  align-items: flex-end;
  gap: 4px;
  height: 200px;
  padding: 0 16px;
}

.bar-item {
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  height: 100%;
  justify-content: flex-end;
}

.bar-fill {
  width: 100%;
  background: linear-gradient(to top, #409eff, #67c23a);
  border-radius: 2px 2px 0 0;
  min-height: 4px;
}

.bar-value {
  font-size: 10px;
  color: #606266;
  margin-top: 4px;
  font-family: monospace;
}

.viz-legend {
  margin-top: 16px;
  display: flex;
  align-items: center;
  gap: 16px;
  padding-top: 12px;
  border-top: 1px solid #e4e7ed;
}

.legend-item {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: #606266;
}

.legend-dot {
  width: 12px;
  height: 12px;
  border-radius: 2px;
}

.legend-dot.is-on {
  background: #409eff;
}

.legend-dot.is-off {
  background: #e4e7ed;
}

.legend-stats {
  margin-left: auto;
  display: flex;
  gap: 16px;
  font-size: 12px;
  color: #909399;
}

.viz-compare {
  margin-top: 16px;
  padding-top: 16px;
  border-top: 1px solid #e4e7ed;
}

.compare-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
  font-weight: 600;
  color: #303133;
}

.hamming-distance {
  font-size: 14px;
  color: #409eff;
}

.compare-grid {
  display: grid;
  grid-template-columns: repeat(16, 1fr);
  gap: 2px;
}

.compare-cell.is-diff {
  background: #f56c6c !important;
}
</style>
