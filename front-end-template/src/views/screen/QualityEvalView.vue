<template>
  <div class="iqa-page">
    <div class="top-bar">
      <h2 class="brand">图像质量评价系统</h2>
      <el-tag :type="serverOnline ? 'success' : 'danger'" effect="plain">
        {{ serverOnline ? '后端在线' : '后端离线' }}
      </el-tag>
    </div>

    <el-card class="hero-card" shadow="never">
      <h1 class="hero-title">上传一张图片，得到质量评分与等级</h1>
      <p class="hero-subtitle">选择评估模型后点击“开始评估”，系统输出质量分数、等级与 64-bit 感知哈希，并自动留痕。</p>
      <div class="chip-list">
        <span class="chip">质量评分</span>
        <span class="chip">等级判定</span>
        <span class="chip">感知哈希</span>
        <span class="chip">自动留痕</span>
      </div>
    </el-card>

    <el-row :gutter="20" class="main-row">
      <el-col :xs="24" :md="8">
        <el-card class="panel-card" shadow="never">
          <template #header>
            <p class="section-title">1. 上传图片</p>
            <p class="section-subtitle">拖拽或点击上传，一次一张</p>
          </template>

          <el-upload
            ref="uploader"
            class="upload-shell"
            :auto-upload="false"
            :limit="1"
            :on-exceed="handleFileExceed"
            :on-change="handleFileChange"
            :show-file-list="false"
            accept="image/*"
            drag
          >
            <el-icon class="el-icon--upload"><upload-filled /></el-icon>
            <div class="el-upload__text">拖拽图片到此 或 <em>点击上传</em></div>
          </el-upload>

          <el-image
            v-if="previewUrl"
            :src="previewUrl"
            fit="contain"
            class="query-preview"
          ></el-image>

          <el-select
            v-model="selectedModel"
            placeholder="选择评估模型"
            class="model-select"
            :disabled="isEvaluating"
          >
            <el-option
              v-for="model in availableModels"
              :key="model.id"
              :label="model.name"
              :value="model.id"
            ></el-option>
          </el-select>

          <el-button
            type="primary"
            class="action-btn pill-btn"
            :disabled="!file || isEvaluating"
            :loading="isEvaluating"
            @click="startEvaluation"
          >
            开始评估
          </el-button>
        </el-card>
      </el-col>

      <el-col :xs="24" :md="16">
        <el-card class="panel-card" shadow="never">
          <template #header>
            <p class="section-title">2. 结果</p>
            <p class="section-subtitle">质量分数、等级与哈希</p>
          </template>

          <div v-if="currentResult" class="result-body">
            <el-alert
              :title="'质量等级：' + currentResult.qualityGrade"
              :type="gradeAlertType(currentResult.qualityGrade)"
              :closable="false"
              show-icon
            ></el-alert>

            <div class="explain-list">
              <div class="explain-item">
                <div class="explain-label">图片名称</div>
                <div class="explain-value" v-text="currentResult.name"></div>
              </div>
              <div class="explain-item">
                <div class="explain-label">64-bit 哈希</div>
                <div class="explain-value" v-text="currentResult.hash || 'N/A'"></div>
              </div>
              <div class="explain-item">
                <div class="explain-label">评估模型</div>
                <div class="explain-value" v-text="currentResult.model || selectedModel"></div>
              </div>
            </div>

            <div class="result-metrics">
              <el-statistic title="质量分数" :value="currentResult.qualityScore"></el-statistic>
              <el-statistic title="评估耗时(ms)" :value="currentResult.evaluateTime"></el-statistic>
            </div>
          </div>

          <div v-else class="result-empty">
            <el-empty description="先上传图片并点击“开始评估”"></el-empty>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <!-- SECTION_3_PLACEHOLDER -->
  </div>
</template>
