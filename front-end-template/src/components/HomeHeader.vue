<template>
    <el-menu
      :default-active="activeIndex"
      mode="horizontal"
      class="w-full bg-white shadow-md px-6"
      router
    >
      <el-menu-item index="/" class="text-lg font-medium">
        <el-icon><House /></el-icon> 首页
      </el-menu-item>
      <el-menu-item index="/quality-eval" class="text-lg font-medium">
        <el-icon><Star /></el-icon> 质量评估
      </el-menu-item>
      <el-menu-item index="/batch-process" class="text-lg font-medium">
        <el-icon><FolderOpened /></el-icon> 批量处理
      </el-menu-item>
      <el-menu-item index="/results" class="text-lg font-medium">
        <el-icon><Document /></el-icon> 结果查看
      </el-menu-item>
      <el-menu-item index="/dashboard" class="text-lg font-medium">
        <el-icon><PieChart /></el-icon> 仪表盘
      </el-menu-item>
      <el-menu-item index="/login" class="ml-auto text-lg font-medium text-red-500" @click="handleLogout">
        <el-icon><SwitchButton /></el-icon> 退出
      </el-menu-item>
    </el-menu>
  </template>

  <script>
  import { defineComponent, ref, watch } from 'vue'
  import { useRoute, useRouter } from 'vue-router'
  import { House, PieChart, SwitchButton, Key, Star, FolderOpened, Document } from '@element-plus/icons-vue'
  import { useAuthStore } from '@/stores/auth'

  export default defineComponent({
    components: {
      House,
      PieChart,
      SwitchButton,
      Key,
      Star,
      FolderOpened,
      Document
    },
    setup() {
      const route = useRoute()
      const router = useRouter()
      const authStore = useAuthStore()
      const activeIndex = ref(route.path)

      watch(() => route.path, (newPath) => {
        activeIndex.value = newPath
      })

      const handleLogout = () => {
        authStore.clearToken()
        router.push('/login')
      }

      return {
        activeIndex,
        handleLogout
      }
    }
  })
  </script>
  
  <style scoped>
  /* 让 Element Plus 菜单和 Tailwind CSS 兼容 */
  :deep(.el-menu-item) {
    @apply px-4 py-2 hover:bg-gray-100 rounded-md;
  }
  </style>
  