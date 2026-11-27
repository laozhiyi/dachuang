<template>
  <div class="quality-score">
    <div class="score-circle" :style="{ '--score-color': scoreColor }">
      <svg viewBox="0 0 100 100" class="score-ring">
        <circle
          cx="50"
          cy="50"
          r="45"
          fill="none"
          stroke="#e4e7ed"
          stroke-width="8"
        />
        <circle
          cx="50"
          cy="50"
          r="45"
          fill="none"
          :stroke="scoreColor"
          stroke-width="8"
          stroke-linecap="round"
          :stroke-dasharray="circumference"
          :stroke-dashoffset="dashOffset"
          transform="rotate(-90 50 50)"
        />
      </svg>
      <div class="score-value">
        <span class="score-number">{{ score }}</span>
        <span class="score-unit">分</span>
      </div>
    </div>

    <div class="score-info">
      <span class="score-grade" :style="{ background: scoreColor }">
        {{ grade }}
      </span>
      <span class="score-desc">{{ description }}</span>
    </div>

    <div v-if="showDetails && details" class="score-details">
      <div class="detail-item">
        <span class="detail-label">纹理清晰度</span>
        <el-progress
          :percentage="details.textureClarity"
          :color="getProgressColor(details.textureClarity)"
          :show-text="false"
        />
        <span class="detail-value">{{ details.textureClarity }}</span>
      </div>
      <div class="detail-item">
        <span class="detail-label">色彩保真度</span>
        <el-progress
          :percentage="details.colorFidelity"
          :color="getProgressColor(details.colorFidelity)"
          :show-text="false"
        />
        <span class="detail-value">{{ details.colorFidelity }}</span>
      </div>
      <div class="detail-item">
        <span class="detail-label">对比度</span>
        <el-progress
          :percentage="details.contrast"
          :color="getProgressColor(details.contrast)"
          :show-text="false"
        />
        <span class="detail-value">{{ details.contrast }}</span>
      </div>
      <div class="detail-item">
        <span class="detail-label">噪声水平</span>
        <el-progress
          :percentage="100 - details.noiseLevel"
          :color="getProgressColor(100 - details.noiseLevel)"
          :show-text="false"
        />
        <span class="detail-value">{{ details.noiseLevel }}</span>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  score: {
    type: Number,
    required: true
  },
  details: {
    type: Object,
    default: null
  },
  showDetails: {
    type: Boolean,
    default: false
  }
})

const circumference = 2 * Math.PI * 45

const dashOffset = computed(() => {
  const percent = Math.min(100, Math.max(0, props.score))
  return circumference - (percent / 100) * circumference
})

const grade = computed(() => {
  if (props.score >= 80) return '优'
  if (props.score >= 60) return '良'
  if (props.score >= 40) return '中'
  return '差'
})

const scoreColor = computed(() => {
  if (props.score >= 80) return '#67C23A'
  if (props.score >= 60) return '#409EFF'
  if (props.score >= 40) return '#E6A23C'
  return '#F56C6C'
})

const description = computed(() => {
  if (props.score >= 80) return '图像质量极佳，几乎无失真'
  if (props.score >= 60) return '图像质量良好，轻微失真'
  if (props.score >= 40) return '图像质量一般，明显失真'
  return '图像质量较差，严重失真'
})

function getProgressColor(value) {
  if (value >= 80) return '#67C23A'
  if (value >= 60) return '#409EFF'
  if (value >= 40) return '#E6A23C'
  return '#F56C6C'
}
</script>

<style scoped>
.quality-score {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 20px;
}

.score-circle {
  position: relative;
  width: 160px;
  height: 160px;
}

.score-ring {
  width: 100%;
  height: 100%;
  transition: stroke-dashoffset 1s ease-in-out;
}

.score-value {
  position: absolute;
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  display: flex;
  align-items: baseline;
  gap: 2px;
}

.score-number {
  font-size: 42px;
  font-weight: 700;
  color: #303133;
}

.score-unit {
  font-size: 16px;
  color: #909399;
}

.score-info {
  margin-top: 16px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
}

.score-grade {
  padding: 4px 16px;
  border-radius: 12px;
  color: #fff;
  font-weight: 600;
  font-size: 14px;
}

.score-desc {
  font-size: 13px;
  color: #606266;
}

.score-details {
  width: 100%;
  margin-top: 20px;
  padding-top: 16px;
  border-top: 1px solid #e4e7ed;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.detail-item {
  display: grid;
  grid-template-columns: 80px 1fr 40px;
  align-items: center;
  gap: 12px;
}

.detail-label {
  font-size: 12px;
  color: #606266;
}

.detail-value {
  font-size: 12px;
  color: #303133;
  text-align: right;
}
</style>
