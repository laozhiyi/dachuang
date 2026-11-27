<template>
  <div class="results-view">
    <div class="page-header">
      <h2 class="page-title">结果查看</h2>
      <p class="page-desc">查看历史评估记录，支持搜索和导出功能</p>
    </div>

    <el-card class="filter-card">
      <el-row :gutter="20">
        <el-col :span="8">
          <el-input
            v-model="searchKeyword"
            placeholder="搜索图像名称"
            clearable
            @clear="handleSearch"
          >
            <template #prefix>
              <el-icon><Search /></el-icon>
            </template>
          </el-input>
        </el-col>
        <el-col :span="6">
          <el-select v-model="filterType" placeholder="哈希类型" clearable>
            <el-option label="全部类型" value="" />
            <el-option label="pHash" value="phash" />
            <el-option label="dHash" value="dhash" />
            <el-option label="aHash" value="ahash" />
            <el-option label="Deep Hash" value="deeplab" />
            <el-option label="ScreenHash 64-bit" value="screenhash" />
          </el-select>
        </el-col>
        <el-col :span="6">
          <el-date-picker
            v-model="dateRange"
            type="daterange"
            range-separator="至"
            start-placeholder="开始日期"
            end-placeholder="结束日期"
          />
        </el-col>
        <el-col :span="4">
          <el-button type="primary" @click="handleSearch">搜索</el-button>
          <el-button @click="resetFilters">重置</el-button>
        </el-col>
      </el-row>
    </el-card>

    <el-card class="results-card">
      <template #header>
        <span>评估记录 ({{ filteredResults.length }})</span>
        <div class="header-actions">
          <el-button @click="exportSelected" :disabled="selectedRows.length === 0">
            导出选中 ({{ selectedRows.length }})
          </el-button>
          <el-button @click="exportAll">导出全部</el-button>
        </div>
      </template>

      <el-table
        ref="tableRef"
        :data="paginatedResults"
        @selection-change="handleSelectionChange"
        stripe
      >
        <el-table-column type="selection" width="50" />
        <el-table-column prop="imageName" label="图像名称" min-width="150" />
        <el-table-column prop="uploadTime" label="上传时间" width="160">
          <template #default="{ row }">
            {{ formatDateTime(row.uploadTime) }}
          </template>
        </el-table-column>
        <el-table-column prop="hashType" label="哈希类型" width="100">
          <template #default="{ row }">
            <el-tag size="small">{{ row.hashType?.toUpperCase() }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="hash" label="哈希值" min-width="120">
          <template #default="{ row }">
            <span class="hash-text">{{ row.hash?.slice(0, 16) }}...</span>
          </template>
        </el-table-column>
        <el-table-column prop="qualityScore" label="质量分数" width="100">
          <template #default="{ row }">
            <el-tag :type="getScoreType(row.qualityScore)">
              {{ row.qualityScore }}分
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="qualityGrade" label="等级" width="80">
          <template #default="{ row }">
            <el-tag :type="getGradeType(row.qualityGrade)">
              {{ row.qualityGrade }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="操作" width="120" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" link size="small" @click="viewDetail(row)">
              查看
            </el-button>
            <el-button type="primary" link size="small" @click="deleteRecord(row)">
              删除
            </el-button>
          </template>
        </el-table-column>
      </el-table>

      <div class="pagination-wrapper">
        <el-pagination
          v-model:current-page="currentPage"
          v-model:page-size="pageSize"
          :page-sizes="[10, 20, 50, 100]"
          :total="filteredResults.length"
          layout="total, sizes, prev, pager, next"
        />
      </div>
    </el-card>

    <!-- 详情对话框 -->
    <el-dialog v-model="detailVisible" title="评估详情" width="600px">
      <el-descriptions v-if="currentDetail" :column="1" border>
        <el-descriptions-item label="图像名称">
          {{ currentDetail.imageName }}
        </el-descriptions-item>
        <el-descriptions-item label="上传时间">
          {{ formatDateTime(currentDetail.uploadTime) }}
        </el-descriptions-item>
        <el-descriptions-item label="哈希类型">
          {{ currentDetail.hashType?.toUpperCase() }}
        </el-descriptions-item>
        <el-descriptions-item label="哈希值">
          <div class="hash-full">{{ currentDetail.hash }}</div>
        </el-descriptions-item>
        <el-descriptions-item label="质量分数">
          {{ currentDetail.qualityScore }} 分
        </el-descriptions-item>
        <el-descriptions-item label="质量等级">
          <el-tag :type="getGradeType(currentDetail.qualityGrade)">
            {{ currentDetail.qualityGrade }}
          </el-tag>
        </el-descriptions-item>
        <el-descriptions-item v-if="currentDetail.details" label="详细评分">
          <div class="detail-scores">
            <span>纹理清晰度: {{ currentDetail.details.textureClarity }}</span>
            <span>色彩保真度: {{ currentDetail.details.colorFidelity }}</span>
            <span>对比度: {{ currentDetail.details.contrast }}</span>
            <span>噪声水平: {{ currentDetail.details.noiseLevel }}</span>
          </div>
        </el-descriptions-item>
      </el-descriptions>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search } from '@element-plus/icons-vue'
import { formatDateTime } from '@/utils/formatUtils'
import { useHistoryStore } from '@/stores/history'

const historyStore = useHistoryStore()

const searchKeyword = ref('')
const filterType = ref('')
const dateRange = ref(null)
const currentPage = ref(1)
const pageSize = ref(10)
const selectedRows = ref([])
const detailVisible = ref(false)
const currentDetail = ref(null)

const filteredResults = computed(() => {
  let results = [...historyStore.records]

  if (searchKeyword.value) {
    results = results.filter(r =>
      r.imageName.toLowerCase().includes(searchKeyword.value.toLowerCase())
    )
  }

  if (filterType.value) {
    results = results.filter(r => r.hashType === filterType.value)
  }

  if (dateRange.value && dateRange.value.length === 2) {
    const [start, end] = dateRange.value
    results = results.filter(r => {
      const time = new Date(r.uploadTime)
      return time >= start && time <= end
    })
  }

  return results
})

const paginatedResults = computed(() => {
  const start = (currentPage.value - 1) * pageSize.value
  const end = start + pageSize.value
  return filteredResults.value.slice(start, end)
})

function handleSearch() {
  currentPage.value = 1
}

function resetFilters() {
  searchKeyword.value = ''
  filterType.value = ''
  dateRange.value = null
  currentPage.value = 1
}

function handleSelectionChange(selection) {
  selectedRows.value = selection
}

function getScoreType(score) {
  if (score >= 80) return 'success'
  if (score >= 60) return 'info'
  if (score >= 40) return 'warning'
  return 'danger'
}

function getGradeType(grade) {
  const types = { '优': 'success', '良': 'info', '中': 'warning', '差': 'danger' }
  return types[grade] || 'info'
}

function viewDetail(row) {
  currentDetail.value = row
  detailVisible.value = true
}

async function deleteRecord(row) {
  try {
    await ElMessageBox.confirm('确定要删除这条记录吗？', '提示', {
      type: 'warning'
    })
    historyStore.removeRecord(row.id)
    ElMessage.success('删除成功')
  } catch {
    // 取消删除
  }
}

function exportSelected() {
  const data = selectedRows.value.map(r => ({
    imageName: r.imageName,
    uploadTime: formatDateTime(r.uploadTime),
    hashType: r.hashType,
    hash: r.hash,
    qualityScore: r.qualityScore,
    qualityGrade: r.qualityGrade
  }))

  downloadFile(JSON.stringify(data, null, 2), `selected-results-${Date.now()}.json`, 'application/json')
  ElMessage.success(`已导出 ${data.length} 条记录`)
}

function exportAll() {
  const data = filteredResults.value.map(r => ({
    imageName: r.imageName,
    uploadTime: formatDateTime(r.uploadTime),
    hashType: r.hashType,
    hash: r.hash,
    qualityScore: r.qualityScore,
    qualityGrade: r.qualityGrade
  }))

  downloadFile(JSON.stringify(data, null, 2), `all-results-${Date.now()}.json`, 'application/json')
  ElMessage.success(`已导出 ${data.length} 条记录`)
}

function downloadFile(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}
</script>

<style scoped>
.results-view {
  padding: 20px;
}

.page-header {
  margin-bottom: 24px;
}

.page-title {
  font-size: 24px;
  font-weight: 600;
  color: #303133;
  margin: 0 0 8px 0;
}

.page-desc {
  font-size: 14px;
  color: #909399;
  margin: 0;
}

.filter-card,
.results-card {
  margin-bottom: 16px;
}

.header-actions {
  display: flex;
  gap: 12px;
}

.hash-text {
  font-family: monospace;
  font-size: 12px;
  color: #606266;
}

.hash-full {
  font-family: monospace;
  font-size: 12px;
  word-break: break-all;
  line-height: 1.6;
  color: #409eff;
}

.detail-scores {
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
  font-size: 13px;
  color: #606266;
}

.pagination-wrapper {
  margin-top: 16px;
  display: flex;
  justify-content: flex-end;
}
</style>
