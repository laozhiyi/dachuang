<template>
  <div class="home-container">
    <!-- 英雄区域 -->
    <div class="hero-section">
      <div class="hero-content">
        <h1 class="hero-title">
          <span class="title-icon">🖼️</span>
          ScreenHash-IQA
        </h1>
        <p class="hero-subtitle">屏幕图像哈希生成与质量评估系统</p>
        <p class="hero-description">
          基于深度学习的屏幕图像哈希分析与自适应质量评估，为您的图像处理流程提供科学的质量参考
        </p>
        <div class="hero-actions">
          <el-button type="primary" size="large" @click="goTo('/hash-analysis')" class="action-btn">
            <el-icon><Search /></el-icon>
            哈希分析
          </el-button>
          <el-button type="success" size="large" @click="goTo('/quality-eval')" class="action-btn">
            <el-icon><Star /></el-icon>
            质量评估
          </el-button>
          <el-button size="large" @click="goTo('/batch-process')" class="action-btn secondary">
            <el-icon><FolderOpened /></el-icon>
            批量处理
          </el-button>
        </div>
      </div>
    </div>

    <!-- 功能特性区 -->
    <div class="features-section">
      <h2 class="section-title">核心功能</h2>
      <div class="features-grid">
        <el-card class="feature-card" shadow="hover" @click="goTo('/hash-analysis')">
          <template #header>
            <div class="feature-header">
              <div class="feature-icon-wrap blue">
                <el-icon :size="28"><Key /></el-icon>
              </div>
              <span class="feature-title">哈希生成与分析</span>
            </div>
          </template>
          <div class="feature-content">
            <p class="feature-desc">支持多种哈希算法，生成图像唯一指纹，快速检测图像相似度</p>
            <ul class="feature-list">
              <li>pHash 感知哈希 · DCT 变换</li>
              <li>dHash 差异哈希 · 像素对比</li>
              <li>aHash 平均哈希 · 均值量化</li>
              <li>汉明距离 · 相似度计算</li>
            </ul>
          </div>
        </el-card>

        <el-card class="feature-card" shadow="hover" @click="goTo('/quality-eval')">
          <template #header>
            <div class="feature-header">
              <div class="feature-icon-wrap green">
                <el-icon :size="28"><Star /></el-icon>
              </div>
              <span class="feature-title">图像质量评估</span>
            </div>
          </template>
          <div class="feature-content">
            <p class="feature-desc">基于超网络架构的自适应深度学习模型，给出 0~100 客观质量分数</p>
            <ul class="feature-list">
              <li>超网络自适应评价</li>
              <li>RGB + HSV 双通道融合</li>
              <li>纹理 / 色彩 / 对比度 / 噪声</li>
              <li>优 / 良 / 中 / 差 四档评级</li>
            </ul>
          </div>
        </el-card>

        <el-card class="feature-card" shadow="hover" @click="goTo('/batch-process')">
          <template #header>
            <div class="feature-header">
              <div class="feature-icon-wrap purple">
                <el-icon :size="28"><Grid /></el-icon>
              </div>
              <span class="feature-title">批量处理</span>
            </div>
          </template>
          <div class="feature-content">
            <p class="feature-desc">一次性处理多张图像，批量生成哈希与评估质量，适合大规模图像筛选</p>
            <ul class="feature-list">
              <li>批量导入 / 进度监控</li>
              <li>批量哈希生成</li>
              <li>批量质量评估</li>
              <li>CSV / JSON 结果导出</li>
            </ul>
          </div>
        </el-card>

        <el-card class="feature-card" shadow="hover">
          <template #header>
            <div class="feature-header">
              <div class="feature-icon-wrap orange">
                <el-icon :size="28"><DataLine /></el-icon>
              </div>
              <span class="feature-title">可视化分析</span>
            </div>
          </template>
          <div class="feature-content">
            <p class="feature-desc">直观的可视化图表，辅助理解哈希特征与质量分布，决策更有依据</p>
            <ul class="feature-list">
              <li>哈希指纹热力图展示</li>
              <li>质量分数环形图</li>
              <li>多图对比柱状图</li>
              <li>评估记录时间线</li>
            </ul>
          </div>
        </el-card>
      </div>
    </div>

    <!-- 算法说明区 -->
    <div class="algorithm-section">
      <h2 class="section-title">支持的图像格式</h2>
      <div class="format-cards">
        <div class="format-card">
          <div class="format-icon">JPG</div>
          <div class="format-info">
            <p class="format-name">JPEG 图像</p>
            <p class="format-desc">最常见的图像格式，支持高压缩比，适合照片和网络传输</p>
          </div>
        </div>
        <div class="format-card">
          <div class="format-icon">PNG</div>
          <div class="format-info">
            <p class="format-name">PNG 图像</p>
            <p class="format-desc">无损压缩，支持透明通道，适合图标和截图</p>
          </div>
        </div>
        <div class="format-card">
          <div class="format-icon">BMP</div>
          <div class="format-info">
            <p class="format-name">BMP 图像</p>
            <p class="format-desc">位图格式，无压缩，保留完整图像信息，适合高质量图像处理</p>
          </div>
        </div>
      </div>
    </div>

    <!-- 快速入口区 -->
    <div class="quick-section">
      <h2 class="section-title">快速开始</h2>
      <div class="quick-cards">
        <div class="quick-card" @click="goTo('/hash-analysis')">
          <div class="quick-icon">🔍</div>
          <h3>哈希分析</h3>
          <p>上传图像，生成多种哈希指纹并可视化展示</p>
          <el-button type="primary" text>立即体验 →</el-button>
        </div>
        <div class="quick-card" @click="goTo('/quality-eval')">
          <div class="quick-icon">⭐</div>
          <h3>质量评估</h3>
          <p>基于深度学习模型，评估图像质量分数与等级</p>
          <el-button type="success" text>立即体验 →</el-button>
        </div>
        <div class="quick-card" @click="goTo('/batch-process')">
          <div class="quick-icon">📦</div>
          <h3>批量处理</h3>
          <p>批量处理大量图像，一键导出评估结果</p>
          <el-button text>立即体验 →</el-button>
        </div>
      </div>
    </div>

    <!-- 技术说明区 -->
    <div class="tech-section">
      <el-alert
        title="技术说明"
        type="info"
        :closable="false"
        show-icon
        class="tech-alert"
      >
        <template #default>
          <div class="tech-content">
            <p>
              <strong>哈希分析</strong>：在前端使用 Canvas API 直接计算 pHash / dHash / aHash，无需上传图像，保护隐私。
            </p>
            <p>
              <strong>质量评估</strong>：前端将图像上传至后端 IQA 服务（FastAPI + PyTorch），由超网络模型推理返回真实质量分数。
            </p>
            <p>
              <strong>后端启动</strong>：质量评估功能需启动后端服务：<code>cd Image_quality_assessment_IQA &amp;&amp; python app.py</code>
            </p>
          </div>
        </template>
      </el-alert>
    </div>

    <!-- 统计数据区 -->
    <div class="stats-section">
      <div class="stats-grid">
        <div class="stat-item">
          <div class="stat-value">3 种</div>
          <div class="stat-label">哈希算法</div>
        </div>
        <div class="stat-item">
          <div class="stat-value">3 种</div>
          <div class="stat-label">图像格式</div>
        </div>
        <div class="stat-item">
          <div class="stat-value">0~100</div>
          <div class="stat-label">质量分数范围</div>
        </div>
        <div class="stat-item">
          <div class="stat-value">4 档</div>
          <div class="stat-label">质量等级</div>
        </div>
      </div>
    </div>
  </div>
</template>

<script>
import { defineComponent } from "vue"
import { useRouter } from "vue-router"
import {
  Search,
  Star,
  FolderOpened,
  Key,
  Grid,
  DataLine
} from "@element-plus/icons-vue"

export default defineComponent({
  name: "HomeContent",
  components: {
    Search,
    Star,
    FolderOpened,
    Key,
    Grid,
    DataLine
  },
  setup() {
    const router = useRouter()

    const goTo = (path) => {
      router.push(path)
    }

    return {
      goTo
    }
  }
})
</script>

<style scoped>
/* 整体容器 */
.home-container {
  min-height: calc(100vh - 120px);
  background: #f5f7fa;
  padding: 0;
}

/* 英雄区域 */
.hero-section {
  background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
  padding: 80px 40px;
  text-align: center;
  color: white;
  position: relative;
  overflow: hidden;
}

.hero-section::before {
  content: '';
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Cg fill='%23ffffff' fill-opacity='0.03'%3E%3Cpath d='M36 34v-4h-2v4h-4v2h4v4h2v-4h4v-2h-4zm0-30V0h-2v4h-4v2h4v4h2V6h4V4h-4zM6 34v-4H4v4H0v2h4v4h2v-4h4v-2H6zM6 4V0H4v4H0v2h4v4h2V6h4V4H6z'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E");
  pointer-events: none;
}

.hero-content {
  position: relative;
  z-index: 2;
  max-width: 800px;
  margin: 0 auto;
}

.hero-title {
  font-size: 52px;
  font-weight: 800;
  margin-bottom: 16px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 16px;
  letter-spacing: -1px;
}

.title-icon {
  font-size: 60px;
}

.hero-subtitle {
  font-size: 22px;
  margin-bottom: 16px;
  opacity: 0.9;
  font-weight: 300;
  letter-spacing: 1px;
}

.hero-description {
  font-size: 16px;
  margin-bottom: 36px;
  opacity: 0.75;
  line-height: 1.8;
  max-width: 600px;
  margin-left: auto;
  margin-right: auto;
}

.hero-actions {
  display: flex;
  gap: 16px;
  justify-content: center;
  flex-wrap: wrap;
}

.action-btn {
  min-width: 160px;
  height: 48px;
  font-size: 16px;
  border-radius: 24px;
}

.action-btn.secondary {
  background: rgba(255, 255, 255, 0.1);
  border-color: rgba(255, 255, 255, 0.3);
  color: #fff;
}

.action-btn.secondary:hover {
  background: rgba(255, 255, 255, 0.2);
}

/* 功能区 */
.features-section {
  padding: 60px 40px;
  background: #f8fafc;
}

.section-title {
  font-size: 30px;
  font-weight: 700;
  text-align: center;
  margin-bottom: 40px;
  color: #1a1a2e;
}

.features-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 24px;
  max-width: 1200px;
  margin: 0 auto;
}

.feature-card {
  border-radius: 16px;
  transition: transform 0.3s ease, box-shadow 0.3s ease;
  cursor: pointer;
  border: none;
}

.feature-card:hover {
  transform: translateY(-6px);
  box-shadow: 0 16px 40px rgba(0, 0, 0, 0.1);
}

.feature-header {
  display: flex;
  align-items: center;
  gap: 14px;
}

.feature-icon-wrap {
  width: 48px;
  height: 48px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #fff;
}

.feature-icon-wrap.blue {
  background: linear-gradient(135deg, #667eea, #764ba2);
}

.feature-icon-wrap.green {
  background: linear-gradient(135deg, #11998e, #38ef7d);
}

.feature-icon-wrap.purple {
  background: linear-gradient(135deg, #a18cd1, #fbc2eb);
}

.feature-icon-wrap.orange {
  background: linear-gradient(135deg, #f093fb, #f5576c);
}

.feature-title {
  font-size: 18px;
  font-weight: 700;
  color: #1a1a2e;
}

.feature-desc {
  font-size: 13px;
  color: #909399;
  margin-bottom: 12px;
  line-height: 1.6;
}

.feature-list {
  list-style: none;
  padding: 0;
  margin: 0;
}

.feature-list li {
  padding: 6px 0;
  color: #606266;
  font-size: 13px;
  border-bottom: 1px solid #f0f0f0;
  display: flex;
  align-items: center;
  gap: 6px;
}

.feature-list li::before {
  content: '✓';
  color: #67C23A;
  font-weight: 700;
}

.feature-list li:last-child {
  border-bottom: none;
}

/* 算法说明区 */
.algorithm-section {
  padding: 60px 40px;
  background: white;
}

.format-cards {
  display: flex;
  gap: 24px;
  max-width: 1000px;
  margin: 0 auto;
  flex-wrap: wrap;
  justify-content: center;
}

.format-card {
  display: flex;
  align-items: center;
  gap: 16px;
  background: #f8fafc;
  padding: 20px 24px;
  border-radius: 12px;
  border: 1px solid #e4e7ed;
  flex: 1;
  min-width: 220px;
}

.format-icon {
  width: 56px;
  height: 56px;
  background: linear-gradient(135deg, #667eea, #764ba2);
  border-radius: 10px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 14px;
  font-weight: 800;
  color: white;
  flex-shrink: 0;
}

.format-name {
  font-size: 15px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 4px;
}

.format-desc {
  font-size: 12px;
  color: #909399;
  line-height: 1.5;
}

/* 快速入口区 */
.quick-section {
  padding: 60px 40px;
  background: #f8fafc;
}

.quick-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 24px;
  max-width: 1000px;
  margin: 0 auto;
}

.quick-card {
  background: white;
  border-radius: 16px;
  padding: 32px 24px;
  text-align: center;
  cursor: pointer;
  transition: transform 0.3s ease, box-shadow 0.3s ease;
  border: 1px solid #e4e7ed;
}

.quick-card:hover {
  transform: translateY(-6px);
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.08);
}

.quick-icon {
  font-size: 48px;
  margin-bottom: 16px;
}

.quick-card h3 {
  font-size: 18px;
  font-weight: 700;
  color: #1a1a2e;
  margin-bottom: 8px;
}

.quick-card p {
  font-size: 13px;
  color: #909399;
  margin-bottom: 20px;
  line-height: 1.6;
}

/* 技术说明区 */
.tech-section {
  padding: 40px;
  background: white;
}

.tech-alert {
  max-width: 800px;
  margin: 0 auto;
  border-radius: 12px;
}

.tech-content p {
  margin: 8px 0;
  line-height: 1.7;
  color: #303133;
  font-size: 14px;
}

.tech-content code {
  background: #f0f0f0;
  padding: 2px 6px;
  border-radius: 4px;
  font-size: 13px;
  font-family: 'Courier New', monospace;
}

/* 统计区 */
.stats-section {
  padding: 60px 40px;
  background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
}

.stats-grid {
  display: flex;
  justify-content: center;
  gap: 80px;
  max-width: 800px;
  margin: 0 auto;
  flex-wrap: wrap;
}

.stat-item {
  text-align: center;
  color: white;
}

.stat-value {
  font-size: 36px;
  font-weight: 800;
  margin-bottom: 8px;
  letter-spacing: -1px;
}

.stat-label {
  font-size: 14px;
  opacity: 0.75;
}

/* 响应式 */
@media (max-width: 768px) {
  .hero-section {
    padding: 50px 20px;
  }

  .hero-title {
    font-size: 34px;
    flex-direction: column;
  }

  .title-icon {
    font-size: 44px;
  }

  .hero-subtitle {
    font-size: 16px;
  }

  .hero-actions {
    flex-direction: column;
    align-items: center;
  }

  .action-btn {
    width: 200px;
  }

  .features-section,
  .algorithm-section,
  .quick-section,
  .stats-section {
    padding: 40px 20px;
  }

  .section-title {
    font-size: 24px;
  }

  .stats-grid {
    gap: 40px;
  }

  .stat-value {
    font-size: 28px;
  }
}
</style>
