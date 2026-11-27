<template>
  <div class="chat-container">
    <!-- 聊天头部 -->
    <div class="chat-header">
      <div class="header-info">
        <el-avatar :size="48" src="/logo.svg" class="ai-avatar" />
        <div class="header-text">
          <h2 class="ai-name">智法通 LegalDoc AI</h2>
          <p class="ai-status">
            <span class="status-dot" :class="connectionStatusClass"></span>
            {{ connectionStatusText }}
          </p>
        </div>
      </div>
      <div class="header-actions">
        <el-button :icon="Refresh" circle @click="clearChat" />
        <el-button :icon="Setting" circle @click="showSettingsDialog = true" />
        <el-button :icon="MoreFilled" circle @click="showMoreMenu" />
      </div>
    </div>

    <!-- 未配置API提示 -->
    <div v-if="showConfigTip" class="config-tip">
      <el-alert
        title="请先配置API密钥"
        type="warning"
        :closable="false"
        show-icon
      >
        <template #default>
          <div>
            <p>您需要先配置腾讯元器的AppKey和AppId才能使用智能对话功能。</p>
            <el-button type="warning" size="small" @click="showSettingsDialog = true">
              立即配置
            </el-button>
          </div>
        </template>
      </el-alert>
    </div>

    <!-- 欢迎消息 -->
    <div v-if="messages.length === 0" class="welcome-section">
      <div class="welcome-icon">⚖️</div>
      <h2 class="welcome-title">您好，我是智法通</h2>
      <p class="welcome-subtitle">您的法律智能助手</p>
      <div class="welcome-features">
        <div class="feature-item">
          <span class="feature-icon">💬</span>
          <span>法律知识问答</span>
        </div>
        <div class="feature-item">
          <span class="feature-icon">📖</span>
          <span>条文解读</span>
        </div>
        <div class="feature-item">
          <span class="feature-icon">📝</span>
          <span>流程指导</span>
        </div>
        <div class="feature-item">
          <span class="feature-icon">📑</span>
          <span>合同审查</span>
        </div>
      </div>
      <div class="suggestion-chips">
        <el-tag
          v-for="suggestion in suggestions"
          :key="suggestion"
          type="info"
          class="suggestion-tag"
          @click="sendSuggestion(suggestion)"
        >
          {{ suggestion }}
        </el-tag>
      </div>
    </div>

    <!-- 消息列表 -->
    <div class="chat-messages" ref="messagesContainer">
      <div
        v-for="(msg, index) in messages"
        :key="index"
        :class="['message-wrapper', msg.role === 'user' ? 'user-message' : 'ai-message']"
      >
        <!-- AI消息 -->
        <template v-if="msg.role === 'assistant'">
          <el-avatar :size="40" src="/logo.svg" class="message-avatar ai-avatar" />
          <div class="message-content ai-content">
            <div class="message-bubble ai-bubble" v-html="formatMessage(msg.content)"></div>
            <div class="message-time">{{ msg.timestamp }}</div>
          </div>
        </template>

        <!-- 用户消息 -->
        <template v-else>
          <div class="message-content user-content">
            <div class="message-bubble user-bubble">{{ msg.content }}</div>
            <div class="message-time">{{ msg.timestamp }}</div>
          </div>
          <el-avatar :size="40" class="message-avatar user-avatar">
            <el-icon><User /></el-icon>
          </el-avatar>
        </template>
      </div>

      <!-- 加载状态 -->
      <div v-if="isLoading" class="loading-indicator">
        <el-avatar :size="40" src="/logo.svg" class="ai-avatar" />
        <div class="loading-dots">
          <span></span>
          <span></span>
          <span></span>
        </div>
      </div>
    </div>

    <!-- 输入区域 -->
    <div class="chat-input-area">
      <div class="input-container">
        <el-input
          v-model="inputMessage"
          type="textarea"
          :rows="1"
          :autosize="{ minRows: 1, maxRows: 4 }"
          placeholder="请输入您的法律问题..."
          @keydown.enter.exact.prevent="sendMessage"
          class="message-input"
        />
        <div class="input-actions">
          <el-button :icon="Microphone" circle disabled />
          <el-button :icon="Picture" circle disabled />
          <el-button
            type="primary"
            :icon="Promotion"
            circle
            :disabled="!inputMessage.trim() || isLoading"
            @click="sendMessage"
            class="send-btn"
          />
        </div>
      </div>
      <div class="input-notice">
        <el-icon><InfoFilled /></el-icon>
        <span>智法通仅供参考，不构成正式法律意见</span>
      </div>
    <!-- API设置对话框 -->
    <el-dialog
      v-model="showSettingsDialog"
      title="API配置"
      width="500px"
      :close-on-click-modal="false"
    >
      <el-form :model="apiConfig" label-width="100px">
        <el-form-item label="AppKey">
          <el-input
            v-model="apiConfig.appKey"
            placeholder="请输入腾讯元器的AppKey"
            show-password
          />
        </el-form-item>
        <el-form-item label="AppId">
          <el-input
            v-model="apiConfig.appId"
            placeholder="请输入腾讯元器的AppId"
          />
        </el-form-item>
        <el-form-item label="API地址">
          <el-input
            :model-value="yuanqiStore.API_BASE_URL"
            disabled
          />
        </el-form-item>
        <!-- 测试连接按钮 -->
        <el-form-item>
          <el-button
            type="info"
            :loading="isTestingConnection"
            @click="testConnection"
            :disabled="!apiConfig.appKey || !apiConfig.appId"
          >
            {{ isTestingConnection ? '测试中...' : '测试连接' }}
          </el-button>
          <!-- 测试结果提示 -->
          <div v-if="testConnectionResult" class="test-result" :class="testConnectionResult.success ? 'success' : 'error'">
            <el-icon v-if="testConnectionResult.success" color="#67C23A"><CircleCheck /></el-icon>
            <el-icon v-else color="#F56C6C"><CircleClose /></el-icon>
            <span>{{ testConnectionResult.success ? '连接成功' : '连接失败' }}</span>
            <span v-if="!testConnectionResult.success && testConnectionResult.error" class="error-detail">
              {{ testConnectionResult.error }}
            </span>
          </div>
        </el-form-item>
        <el-form-item>
          <el-alert
            title="如何获取API密钥？"
            type="info"
            :closable="false"
            show-icon
          >
            <template #default>
              <div class="api-help">
                <p>1. 登录腾讯元器平台（yuanqi.tencent.com）</p>
                <p>2. 创建或选择一个智能体</p>
                <p>3. 在智能体设置中找到AppKey和AppId</p>
                <p>4. 将获取的密钥填入上方输入框</p>
              </div>
            </template>
          </el-alert>
        </el-form-item>
      </el-form>
      <template #footer>
        <div class="dialog-footer">
          <el-button @click="clearApiConfig">清除配置</el-button>
          <el-button @click="showSettingsDialog = false">取消</el-button>
          <el-button type="primary" @click="saveApiConfig">保存</el-button>
        </div>
      </template>
    </el-dialog>

    <!-- 更多菜单 -->
    <el-popover
      placement="bottom-end"
      :width="200"
      trigger="click"
      v-model:visible="showPopover"
    >
      <template #reference>
        <el-button :icon="MoreFilled" circle />
      </template>
      <div class="more-menu">
        <div class="menu-item" @click="showWechatInfo = true">
          <el-icon><Connection /></el-icon>
          <span>微信接入方式</span>
        </div>
        <div class="menu-item" @click="showSettingsDialog = true">
          <el-icon><Setting /></el-icon>
          <span>API设置</span>
        </div>
        <div class="menu-item" @click="exportChat">
          <el-icon><Download /></el-icon>
          <span>导出聊天记录</span>
        </div>
      </div>
    </el-popover>
  </div>

  <!-- 微信小程序调用提示 -->
  <div class="wechat-info-section" v-if="showWechatInfo">
      <el-card class="wechat-info-card">
        <template #header>
          <div class="wechat-info-header">
            <span>微信小程序调用方式</span>
            <el-button text @click="showWechatInfo = false">
              <el-icon><Close /></el-icon>
            </el-button>
          </div>
        </template>
        <div class="wechat-info-content">
          <el-descriptions :column="1" border>
            <el-descriptions-item label="小程序路径">
              <code>pages/agentChat/index?showAuthDirectly=1&agentId=f3I9NtrXHzoV</code>
            </el-descriptions-item>
            <el-descriptions-item label="AppID">
              <code>wxd5201eb08d2fa15c</code>
            </el-descriptions-item>
            <el-descriptions-item label="原始ID">
              <code>gh_0ed02e873abc</code>
            </el-descriptions-item>
            <el-descriptions-item label="明文URL Scheme">
              <code>weixin://dl/business/?appid=wxd5201eb08d2fa15c&path=pages/agentChat/index&query=showAuthDirectly%3D1%26id%3Df3I9NtrXHzoV</code>
            </el-descriptions-item>
          </el-descriptions>
        </div>
      </el-card>
    </div>
  </div>
</template>

<script>
import { defineComponent, ref, onMounted, nextTick, watch, computed } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  User,
  Refresh,
  MoreFilled,
  Microphone,
  Picture,
  Promotion,
  InfoFilled,
  Close,
  Setting,
  Connection,
  Download,
  CircleCheck,
  CircleClose
} from "@element-plus/icons-vue";
import { ElMessage, ElMessageBox } from "element-plus";
import { useYuanqiStore } from "@/stores/yuanqi";

export default defineComponent({
  name: "ChatView",
  components: {
    User,
    Refresh,
    MoreFilled,
    Microphone,
    Picture,
    Promotion,
    InfoFilled,
    Close,
    Setting,
    Connection,
    Download,
    CircleCheck,
    CircleClose
  },
  setup() {
    const route = useRoute();
    const router = useRouter();
    const yuanqiStore = useYuanqiStore();
    const messagesContainer = ref(null);

    // 消息列表
    const messages = ref([]);

    // 输入消息
    const inputMessage = ref("");

    // 加载状态
    const isLoading = ref(false);

    // 显示微信信息
    const showWechatInfo = ref(false);

    // 显示设置对话框
    const showSettingsDialog = ref(false);

    // 显示配置提示
    const showConfigTip = ref(false);

    // 测试连接中状态
    const isTestingConnection = ref(false);

    // 测试连接结果
    const testConnectionResult = ref(null); // { success: true/false, message: string }

    // 连接状态计算属性
    const connectionStatusText = computed(() => {
      if (isTestingConnection.value) {
        return '连接中...';
      }
      if (testConnectionResult.value) {
        return testConnectionResult.value.success ? '已连接' : '未连接';
      }
      return yuanqiStore.isConfigured ? '已配置' : '未配置';
    });

    const connectionStatusClass = computed(() => {
      if (isTestingConnection.value) {
        return 'connecting';
      }
      if (testConnectionResult.value) {
        return testConnectionResult.value.success ? 'connected' : 'disconnected';
      }
      return yuanqiStore.isConfigured ? 'configured' : 'unconfigured';
    });

    // 显示更多菜单
    const showPopover = ref(false);

    // API配置表单 - 统一字段名
    const apiConfig = ref({
      appKey: "",  // 对应 app_key
      appId: ""    // 对应 assistant_id
    });

    // 建议问题
    const suggestions = [
      "租房合同没到期房东要涨价可以拒绝吗？",
      "网购商品质量问题如何维权？",
      "劳动仲裁怎么申请？",
      "交通事故责任如何划分？",
      "公司无故辞退能要求什么赔偿？"
    ];

    // 获取当前时间
    function getCurrentTime() {
      const now = new Date();
      const hours = now.getHours().toString().padStart(2, "0");
      const minutes = now.getMinutes().toString().padStart(2, "0");
      return `${hours}:${minutes}`;
    }

    // 格式化消息（支持Markdown）
    function formatMessage(content) {
      // 简单的格式化处理
      return content
        .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
        .replace(/\n/g, "<br>")
        .replace(/-(.*?)/g, "<li>$1</li>")
        .replace(/【(.*?)】/g, '<span class="highlight-tag">【$1】</span>');
    }

    // 显示更多菜单
    function showMoreMenu() {
      showPopover.value = !showPopover.value;
    }

    // 保存API配置
    function saveApiConfig() {
      // 验证 appKey (app_key) 和 appId (assistant_id)
      if (!apiConfig.value.appKey || !apiConfig.value.appId) {
        ElMessage.warning("请填写完整的API配置信息（AppKey 和 AppId）");
        return;
      }
      // appKey -> app_key, appId -> assistant_id
      yuanqiStore.saveConfig(apiConfig.value.appKey, apiConfig.value.appId);
      showSettingsDialog.value = false;
      showConfigTip.value = false;
      ElMessage.success("API配置已保存");
    }

    // 测试API连接
    async function testConnection() {
      if (!apiConfig.value.appKey || !apiConfig.value.appId) {
        ElMessage.warning("请填写完整的API配置信息后再测试");
        return;
      }

      isTestingConnection.value = true;
      testConnectionResult.value = null;

      try {
        // 设置超时控制器
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 30000); // 30秒超时

        const response = await fetch('/api/yuanqi/test', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json'
          },
          body: JSON.stringify({
            app_key: apiConfig.value.appKey,
            assistant_id: apiConfig.value.appId
          }),
          signal: controller.signal
        });

        clearTimeout(timeoutId);

        // 检查响应状态
        if (!response.ok) {
          const errorText = await response.text();
          console.error('[智法通] 测试连接失败:', response.status, errorText);
          testConnectionResult.value = {
            success: false,
            error: `服务器错误 (${response.status}): ${errorText.substring(0, 100)}`
          };
          ElMessage.error(`测试失败：服务器返回 ${response.status}`);
          isTestingConnection.value = false;
          return;
        }

        // 解析JSON响应
        let result;
        try {
          result = await response.json();
        } catch (parseError) {
          console.error('[智法通] 解析响应失败:', parseError);
          testConnectionResult.value = {
            success: false,
            error: '响应格式错误，无法解析服务器返回'
          };
          ElMessage.error("测试失败：响应格式错误");
          isTestingConnection.value = false;
          return;
        }

        testConnectionResult.value = result;
        console.log('[智法通] 测试连接结果:', result);

        if (result.success) {
          ElMessage.success("连接成功！API配置正确");
          // 测试成功后自动保存配置
          yuanqiStore.saveConfig(apiConfig.value.appKey, apiConfig.value.appId);
          showConfigTip.value = false;
        } else {
          ElMessage.error("连接失败：" + (result.error || '未知错误'));
        }
      } catch (error) {
        console.error('[智法通] 测试连接异常:', error);

        // 判断是否为超时错误
        if (error.name === 'AbortError') {
          testConnectionResult.value = {
            success: false,
            error: '请求超时，请检查网络连接或服务器状态'
          };
          ElMessage.error("测试失败：请求超时（30秒）");
        } else {
          testConnectionResult.value = {
            success: false,
            error: '网络请求失败：' + error.message
          };
          ElMessage.error("测试失败：" + error.message);
        }
      } finally {
        isTestingConnection.value = false;
      }
    }

    // 清除API配置
    function clearApiConfig() {
      yuanqiStore.clearConfig();
      apiConfig.value.appKey = "";
      apiConfig.value.appId = "";
      showConfigTip.value = true;
      ElMessage.success("API配置已清除");
    }

    // 导出聊天记录
    async function exportChat() {
      if (messages.value.length === 0) {
        ElMessage.warning("暂无聊天记录可导出");
        return;
      }

      try {
        const content = messages.value
          .map(msg => {
            const role = msg.role === "user" ? "我" : "智法通";
            return `[${msg.timestamp}] ${role}：${msg.content}`;
          })
          .join("\n\n");

        const blob = new Blob([content], { type: "text/plain" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = `智法通聊天记录_${new Date().toLocaleDateString()}.txt`;
        link.click();
        URL.revokeObjectURL(url);

        ElMessage.success("聊天记录已导出");
      } catch (error) {
        ElMessage.error("导出失败，请重试");
      }
    }

    // 发送消息
    async function sendMessage() {
      const content = inputMessage.value.trim();
      if (!content || isLoading.value) return;

      // 检查API配置
      if (!yuanqiStore.isConfigured) {
        showConfigTip.value = true;
        ElMessage.warning("请先配置API密钥");
        return;
      }

      // 添加用户消息
      messages.value.push({
        role: "user",
        content: content,
        timestamp: getCurrentTime()
      });

      inputMessage.value = "";
      isLoading.value = true;

      // 滚动到底部
      await nextTick();
      scrollToBottom();

      try {
        // 调用真实的腾讯元器API
        await callYuanqiAPI(content);
      } catch (error) {
        ElMessage.error(error.message || "发送消息失败，请重试");
      } finally {
        isLoading.value = false;
      }
    }

    // 调用腾讯元器API
    async function callYuanqiAPI(userMessage) {
      // 获取当前消息列表长度，用于定位AI占位消息
      const aiMessageIndex = messages.value.length;

      // 准备消息历史（取之前的有效历史消息，不包含当前消息）
      const historyMessages = messages.value
        .filter(msg => msg.content && msg.content.trim())
        .map(msg => ({
          role: msg.role === "user" ? "user" : "assistant",
          content: msg.content
        }));

      // 添加当前用户消息（只添加到historyMessages）
      historyMessages.push({
        role: "user",
        content: userMessage
      });

      // 添加助手占位消息
      messages.value.push({
        role: "assistant",
        content: "",
        timestamp: getCurrentTime()
      });

      // 调用API
      await yuanqiStore.sendMessage(
        "user_" + Date.now(),
        historyMessages,
        // 流式数据回调
        (chunk) => {
          messages.value[aiMessageIndex].content += chunk;
          nextTick(() => {
            scrollToBottom();
          });
        },
        // 完成回调
        (fullContent) => {
          messages.value[aiMessageIndex].content = fullContent;
          nextTick(() => {
            scrollToBottom();
          });
        },
        // 错误回调
        (errorMessage) => {
          messages.value[aiMessageIndex].content =
            "抱歉，发生了错误：" + errorMessage + "\n\n请检查API配置或稍后重试。";
          nextTick(() => {
            scrollToBottom();
          });
        }
      );
    }

    // 发送建议问题
    async function sendSuggestion(suggestion) {
      inputMessage.value = suggestion;
      await sendMessage();
    }

    // 清空聊天
    function clearChat() {
      messages.value = [];
      ElMessage.success("聊天记录已清空");
    }

    // 滚动到底部
    function scrollToBottom() {
      if (messagesContainer.value) {
        messagesContainer.value.scrollTop = messagesContainer.value.scrollHeight;
      }
    }

    // 初始化
    onMounted(() => {
      // 加载保存的API配置
      apiConfig.value.appKey = yuanqiStore.appKey;
      apiConfig.value.appId = yuanqiStore.appId;

      // 检查是否已配置
      showConfigTip.value = !yuanqiStore.isConfigured;

      // 检查是否有预设问题
      if (route.query.question) {
        inputMessage.value = route.query.question;
        // 自动发送预设问题
        nextTick(() => {
          sendMessage();
        });
      }

      // 监听微信调用
      if (route.query.from === "wechat") {
        showWechatInfo.value = true;
      }
    });

    // 监听路由变化
    watch(
      () => route.query.question,
      (newQuestion) => {
        if (newQuestion) {
          inputMessage.value = newQuestion;
          sendMessage();
        }
      }
    );

    // 监听配置变化，清除测试结果
    watch(
      () => [apiConfig.value.appKey, apiConfig.value.appId],
      () => {
        testConnectionResult.value = null;
      }
    );

    return {
      messages,
      inputMessage,
      isLoading,
      messagesContainer,
      suggestions,
      showWechatInfo,
      showSettingsDialog,
      showConfigTip,
      showPopover,
      apiConfig,
      yuanqiStore,
      sendMessage,
      sendSuggestion,
      clearChat,
      formatMessage,
      saveApiConfig,
      clearApiConfig,
      showMoreMenu,
      exportChat,
      testConnection,
      isTestingConnection,
      testConnectionResult,
      connectionStatusText,
      connectionStatusClass,
      // 图标组件
      User,
      Refresh,
      MoreFilled,
      Microphone,
      Picture,
      Promotion,
      InfoFilled,
      Close,
      Setting,
      Connection,
      Download,
      CircleCheck,
      CircleClose
    };
  }
});
</script>

<style scoped>
/* 整体容器 */
.chat-container {
  display: flex;
  flex-direction: column;
  height: calc(100vh - 60px);
  background: #f5f7fa;
  position: relative;
}

/* 聊天头部 */
.chat-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 16px 24px;
  background: white;
  border-bottom: 1px solid #e4e7ed;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}

.header-info {
  display: flex;
  align-items: center;
  gap: 12px;
}

.ai-avatar {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  font-size: 24px;
}

.header-text {
  display: flex;
  flex-direction: column;
}

.ai-name {
  font-size: 18px;
  font-weight: 600;
  color: #2d3748;
  margin: 0;
}

.ai-status {
  font-size: 12px;
  color: #718096;
  margin: 4px 0 0 0;
  display: flex;
  align-items: center;
  gap: 6px;
}

.status-dot {
  width: 8px;
  height: 8px;
  background: #909399;
  border-radius: 50%;
  transition: background-color 0.3s ease;
}

.status-dot.configured {
  background: #909399;
}

.status-dot.connecting {
  background: #E6A23C;
  animation: pulse 1s ease-in-out infinite;
}

.status-dot.connected {
  background: #67C23A;
  animation: pulse 2s ease-in-out infinite;
}

.status-dot.disconnected {
  background: #F56C6C;
}

.status-dot.unconfigured {
  background: #909399;
}

@keyframes pulse {
  0%, 100% {
    opacity: 1;
  }
  50% {
    opacity: 0.5;
  }
}

.header-actions {
  display: flex;
  gap: 8px;
}

/* 欢迎区域 */
.welcome-section {
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 40px 20px;
  text-align: center;
}

.welcome-icon {
  font-size: 80px;
  margin-bottom: 24px;
  animation: float 3s ease-in-out infinite;
}

@keyframes float {
  0%, 100% {
    transform: translateY(0);
  }
  50% {
    transform: translateY(-10px);
  }
}

.welcome-title {
  font-size: 32px;
  font-weight: 700;
  color: #2d3748;
  margin: 0 0 8px 0;
}

.welcome-subtitle {
  font-size: 16px;
  color: #718096;
  margin: 0 0 32px 0;
}

.welcome-features {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 16px;
  max-width: 600px;
  margin-bottom: 32px;
}

.feature-item {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 12px 16px;
  background: white;
  border-radius: 8px;
  box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
  font-size: 14px;
  color: #4a5568;
}

.feature-icon {
  font-size: 20px;
}

.suggestion-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  justify-content: center;
  max-width: 700px;
}

.suggestion-tag {
  cursor: pointer;
  padding: 10px 16px;
  font-size: 14px;
  border-radius: 20px;
  transition: all 0.3s ease;
  border: 1px solid #e2e8f0;
  background: white;
  color: #4a5568;
}

.suggestion-tag:hover {
  transform: translateY(-2px);
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
  border-color: #667eea;
  color: #667eea;
}

/* 消息列表 */
.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.message-wrapper {
  display: flex;
  gap: 12px;
  max-width: 80%;
}

.user-message {
  align-self: flex-end;
  flex-direction: row-reverse;
}

.ai-message {
  align-self: flex-start;
}

.message-avatar {
  flex-shrink: 0;
}

.user-avatar {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
}

.message-content {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.message-bubble {
  padding: 12px 16px;
  border-radius: 12px;
  line-height: 1.6;
  font-size: 14px;
}

.ai-bubble {
  background: white;
  color: #2d3748;
  border-bottom-left-radius: 4px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}

.user-bubble {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
  border-bottom-right-radius: 4px;
}

.message-time {
  font-size: 12px;
  color: #a0aec0;
  text-align: right;
}

/* 加载指示器 */
.loading-indicator {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 12px 0;
}

.loading-dots {
  display: flex;
  gap: 4px;
}

.loading-dots span {
  width: 8px;
  height: 8px;
  background: #667eea;
  border-radius: 50%;
  animation: bounce 1.4s ease-in-out infinite both;
}

.loading-dots span:nth-child(1) {
  animation-delay: -0.32s;
}

.loading-dots span:nth-child(2) {
  animation-delay: -0.16s;
}

@keyframes bounce {
  0%, 80%, 100% {
    transform: scale(0);
  }
  40% {
    transform: scale(1);
  }
}

/* 输入区域 */
.chat-input-area {
  padding: 16px 24px;
  background: white;
  border-top: 1px solid #e4e7ed;
}

.input-container {
  display: flex;
  align-items: flex-end;
  gap: 12px;
  margin-bottom: 8px;
}

.message-input {
  flex: 1;
}

.message-input :deep(.el-textarea__inner) {
  border-radius: 20px;
  padding: 12px 16px;
  resize: none;
  font-size: 14px;
  line-height: 1.6;
  border: 1px solid #e4e7ed;
  transition: border-color 0.3s ease;
}

.message-input :deep(.el-textarea__inner:focus) {
  border-color: #667eea;
}

.input-actions {
  display: flex;
  gap: 8px;
}

.send-btn {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  border: none;
  transition: transform 0.3s ease, box-shadow 0.3s ease;
}

.send-btn:hover:not(:disabled) {
  transform: scale(1.1);
  box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
}

.send-btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.input-notice {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: #a0aec0;
}

/* 微信信息卡片 */
.wechat-info-section {
  position: fixed;
  top: 80px;
  right: 24px;
  z-index: 1000;
  max-width: 500px;
}

.wechat-info-card {
  border-radius: 12px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.15);
}

.wechat-info-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.wechat-info-content code {
  font-family: Consolas, Monaco, "Courier New", monospace;
  font-size: 12px;
  background: #f7fafc;
  padding: 2px 6px;
  border-radius: 4px;
  word-break: break-all;
}

/* 响应式设计 */
@media (max-width: 768px) {
  .chat-header {
    padding: 12px 16px;
  }

  .header-info {
    gap: 8px;
  }

  .ai-name {
    font-size: 16px;
  }

  .message-wrapper {
    max-width: 90%;
  }

  .chat-input-area {
    padding: 12px 16px;
  }

  .input-actions {
    gap: 6px;
  }

  .wechat-info-section {
    left: 16px;
    right: 16px;
    max-width: none;
  }
}

/* 高亮标签样式 */
:deep(.highlight-tag) {
  background: #fef3c7;
  padding: 2px 6px;
  border-radius: 4px;
  color: #d97706;
  font-weight: 600;
}

/* 测试连接结果样式 */
.test-result {
  display: inline-flex;
  align-items: center;
  margin-left: 12px;
  font-size: 14px;
  gap: 6px;
}

.test-result.success {
  color: #67c23a;
}

.test-result.error {
  color: #f56c6c;
}

.test-result .error-detail {
  color: #909399;
  font-size: 12px;
  margin-left: 4px;
}

/* 滚动条样式 */
.chat-messages::-webkit-scrollbar {
  width: 6px;
}

.chat-messages::-webkit-scrollbar-thumb {
  background: #cbd5e0;
  border-radius: 3px;
}

.chat-messages::-webkit-scrollbar-track {
  background: #f7fafc;
}

/* 配置提示样式 */
.config-tip {
  padding: 12px 24px;
  background: #fff7e6;
  border-bottom: 1px solid #ffe7ba;
}

.config-tip .el-alert {
  background: transparent;
  padding: 8px 12px;
}

.config-tip p {
  margin: 8px 0;
  color: #666;
}

.config-tip .el-button {
  margin-top: 8px;
}

/* API帮助信息样式 */
.api-help p {
  margin: 4px 0;
  font-size: 13px;
  line-height: 1.5;
}

/* 对话框样式 */
.dialog-footer {
  display: flex;
  justify-content: flex-end;
  gap: 12px;
}

/* 更多菜单样式 */
.more-menu {
  display: flex;
  flex-direction: column;
}

.menu-item {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 10px 12px;
  cursor: pointer;
  border-radius: 6px;
  transition: background-color 0.2s;
  font-size: 14px;
  color: #333;
}

.menu-item:hover {
  background-color: #f5f7fa;
}

.menu-item .el-icon {
  font-size: 16px;
}
</style>
