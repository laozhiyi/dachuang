<template>
  <div class="p-6">
    <h2 class="text-2xl font-semibold text-gray-700 mb-6">数据看板</h2>

    <!-- 统计卡片 -->
    <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6 mb-6">
      <el-card class="stat-card shadow-md hover:shadow-lg">
        <div class="stat-card-inner">
          <div class="stat-info">
            <p class="stat-label">已评估图像</p>
            <p class="stat-value">{{ stats.totalImages }}</p>
            <p class="stat-sub">累计处理数量</p>
          </div>
          <div class="stat-icon-wrap blue">
            <el-icon :size="28"><Picture /></el-icon>
          </div>
        </div>
      </el-card>

      <el-card class="stat-card shadow-md hover:shadow-lg">
        <div class="stat-card-inner">
          <div class="stat-info">
            <p class="stat-label">平均质量分数</p>
            <p class="stat-value">{{ stats.avgScore }}</p>
            <p class="stat-sub">近期评估均值</p>
          </div>
          <div class="stat-icon-wrap green">
            <el-icon :size="28"><Star /></el-icon>
          </div>
        </div>
      </el-card>

      <el-card class="stat-card shadow-md hover:shadow-lg">
        <div class="stat-card-inner">
          <div class="stat-info">
            <p class="stat-label">哈希生成次数</p>
            <p class="stat-value">{{ stats.totalHashes }}</p>
            <p class="stat-sub">三种算法统计</p>
          </div>
          <div class="stat-icon-wrap purple">
            <el-icon :size="28"><Key /></el-icon>
          </div>
        </div>
      </el-card>

      <el-card class="stat-card shadow-md hover:shadow-lg">
        <div class="stat-card-inner">
          <div class="stat-info">
            <p class="stat-label">支持格式</p>
            <p class="stat-value">{{ stats.formats }}</p>
            <p class="stat-sub">jpg / png / bmp</p>
          </div>
          <div class="stat-icon-wrap orange">
            <el-icon :size="28"><FolderOpened /></el-icon>
          </div>
        </div>
      </el-card>
    </div>

    <!-- 图表区 -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
      <!-- 质量分数趋势 -->
      <el-card class="shadow-md">
        <template #header>
          <div class="flex justify-between items-center">
            <span class="text-base font-semibold text-gray-700">质量分数分布</span>
          </div>
        </template>
        <v-chart class="h-72" :option="scoreDistOption"></v-chart>
      </el-card>

      <!-- 质量等级占比 -->
      <el-card class="shadow-md">
        <template #header>
          <div class="flex justify-between items-center">
            <span class="text-base font-semibold text-gray-700">质量等级分布</span>
          </div>
        </template>
        <v-chart class="h-72" :option="gradeDistOption"></v-chart>
      </el-card>
    </div>

    <!-- 最近评估记录 -->
    <el-card class="shadow-md">
      <template #header>
        <div class="flex justify-between items-center">
          <span class="text-base font-semibold text-gray-700">最近评估记录</span>
          <el-button text @click="$router.push('/quality-eval')">
            <el-icon><ArrowRight /></el-icon>
            查看全部
          </el-button>
        </div>
      </template>
      <el-table :data="recentRecords" stripe>
        <el-table-column prop="name" label="图像名称" min-width="200" />
        <el-table-column prop="score" label="质量分数" width="120" align="center">
          <template #default="{ row }">
            <el-tag :type="getScoreTag(row.score)">{{ row.score }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="grade" label="等级" width="80" align="center" />
        <el-table-column prop="time" label="评估时间" width="180" />
        <el-table-column label="操作" width="120" align="center">
          <template #default="{ row }">
            <el-button link type="primary" @click="viewDetail(row)">详情</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<script setup>
import { ref } from "vue"
import { Picture, Star, Key, FolderOpened, ArrowRight } from "@element-plus/icons-vue"
import { use } from "echarts/core"
import { CanvasRenderer } from "echarts/renderers"
import { PieChart, BarChart } from "echarts/charts"
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
} from "echarts/components"
import VChart from "vue-echarts"

use([CanvasRenderer, PieChart, BarChart, GridComponent, TooltipComponent, LegendComponent])

const stats = ref({
  totalImages: 0,
  avgScore: '--',
  totalHashes: 0,
  formats: '3 种'
})

const recentRecords = ref([])

function getScoreTag(score) {
  if (!score) return ''
  if (score >= 80) return 'success'
  if (score >= 60) return ''
  if (score >= 40) return 'warning'
  return 'danger'
}

function viewDetail(row) {
  console.log('查看详情:', row)
}

const scoreDistOption = ref({
  tooltip: {
    trigger: 'axis',
    axisPointer: { type: 'shadow' }
  },
  grid: {
    left: '3%',
    right: '4%',
    bottom: '3%',
    top: '10%',
    containLabel: true
  },
  xAxis: {
    type: 'category',
    data: ['0-20', '20-40', '40-60', '60-80', '80-100'],
    axisLabel: { color: '#606266' }
  },
  yAxis: {
    type: 'value',
    axisLabel: { color: '#606266' }
  },
  series: [
    {
      name: '图像数量',
      type: 'bar',
      data: [2, 5, 12, 28, 53],
      itemStyle: {
        color: function(params) {
          const colors = ['#F56C6C', '#E6A23C', '#409EFF', '#67C23A', '#67C23A']
          return colors[params.dataIndex]
        }
      },
      barWidth: '50%'
    }
  ]
})

const gradeDistOption = ref({
  tooltip: {
    trigger: 'item',
    formatter: '{b}: {c} 张 ({d}%)'
  },
  legend: {
    bottom: '5%',
    left: 'center'
  },
  series: [
    {
      name: '质量等级',
      type: 'pie',
      radius: ['40%', '70%'],
      avoidLabelOverlap: false,
      itemStyle: {
        borderRadius: 6,
        borderColor: '#fff',
        borderWidth: 2
      },
      label: {
        show: true,
        formatter: '{b}\n{c} 张'
      },
      data: [
        { value: 53, name: '优', itemStyle: { color: '#67C23A' } },
        { value: 28, name: '良', itemStyle: { color: '#409EFF' } },
        { value: 12, name: '中', itemStyle: { color: '#E6A23C' } },
        { value: 5, name: '差', itemStyle: { color: '#F56C6C' } }
      ]
    }
  ]
})
</script>

<style scoped>
.stat-card-inner {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.stat-info {
  flex: 1;
}

.stat-label {
  font-size: 13px;
  color: #909399;
  margin-bottom: 4px;
}

.stat-value {
  font-size: 28px;
  font-weight: 700;
  color: #303133;
  line-height: 1.2;
}

.stat-sub {
  font-size: 11px;
  color: #c0c4cc;
  margin-top: 4px;
}

.stat-icon-wrap {
  width: 52px;
  height: 52px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #fff;
  flex-shrink: 0;
  margin-left: 12px;
}

.stat-icon-wrap.blue {
  background: linear-gradient(135deg, #667eea, #764ba2);
}

.stat-icon-wrap.green {
  background: linear-gradient(135deg, #11998e, #38ef7d);
}

.stat-icon-wrap.purple {
  background: linear-gradient(135deg, #a18cd1, #fbc2eb);
}

.stat-icon-wrap.orange {
  background: linear-gradient(135deg, #f093fb, #f5576c);
}

:deep(.el-card) {
  @apply border border-gray-200;
  border-radius: 12px;
}
</style>
