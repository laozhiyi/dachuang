<template>
  <div class="result-chart">
    <div ref="chartRef" class="chart-container"></div>
  </div>
</template>

<script setup>
import { ref, onMounted, watch, onBeforeUnmount } from 'vue'
import * as echarts from 'echarts'

const props = defineProps({
  type: {
    type: String,
    default: 'bar' // bar, line, histogram
  },
  title: {
    type: String,
    default: ''
  },
  xData: {
    type: Array,
    default: () => []
  },
  yData: {
    type: Array,
    default: () => []
  },
  yLabel: {
    type: String,
    default: ''
  },
  colors: {
    type: Array,
    default: () => ['#409EFF', '#67C23A', '#E6A23C', '#F56C6C']
  }
})

const chartRef = ref(null)
let chartInstance = null

function initChart() {
  if (!chartRef.value) return

  chartInstance = echarts.init(chartRef.value)

  const option = {
    title: {
      text: props.title,
      left: 'center',
      textStyle: {
        fontSize: 14,
        fontWeight: 500
      }
    },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' }
    },
    grid: {
      left: '3%',
      right: '4%',
      bottom: '3%',
      top: props.title ? '20%' : '10%',
      containLabel: true
    },
    xAxis: {
      type: 'category',
      data: props.xData,
      axisLabel: {
        rotate: props.xData.length > 6 ? 45 : 0,
        fontSize: 11
      }
    },
    yAxis: {
      type: 'value',
      name: props.yLabel,
      nameTextStyle: {
        fontSize: 11
      },
      min: props.type === 'histogram' ? 0 : undefined,
      max: props.type === 'histogram' ? 100 : undefined
    },
    series: [{
      type: props.type === 'histogram' ? 'bar' : props.type,
      data: props.yData,
      itemStyle: {
        color: (params) => {
          if (props.type === 'histogram') {
            const score = props.yData[params.dataIndex]
            if (score >= 80) return '#67C23A'
            if (score >= 60) return '#409EFF'
            if (score >= 40) return '#E6A23C'
            return '#F56C6C'
          }
          return props.colors[params.dataIndex % props.colors.length]
        },
        borderRadius: props.type === 'histogram' ? 4 : 0
      },
      barWidth: props.type === 'histogram' ? '60%' : undefined
    }]
  }

  chartInstance.setOption(option)
}

function updateChart() {
  if (chartInstance) {
    chartInstance.dispose()
    initChart()
  }
}

function resize() {
  chartInstance?.resize()
}

onMounted(() => {
  initChart()
  window.addEventListener('resize', resize)
})

watch(() => [props.xData, props.yData, props.type], () => {
  updateChart()
}, { deep: true })

onBeforeUnmount(() => {
  window.removeEventListener('resize', resize)
  chartInstance?.dispose()
})
</script>

<style scoped>
.result-chart {
  width: 100%;
  min-height: 300px;
}

.chart-container {
  width: 100%;
  height: 300px;
}
</style>
