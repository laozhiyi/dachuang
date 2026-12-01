import { createRouter, createWebHistory } from 'vue-router'
import { useAuthStore } from '@/stores/auth'
import HomeView from '@/views/HomeView.vue'

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    {
      path: '/',
      component: HomeView,
      meta: { requiresAuth: true },
      children: [
        {
          path: '',
          name: 'home',
          component: () => import('@/views/screen/QualityEvalView.vue')
        },
        {
          path: 'dashboard',
          name: 'dashboard',
          component: () => import('@/views/home/Dashboard.vue')
        },
        {
          path: 'chat',
          name: 'chat',
          component: () => import('@/views/screen/ChatView.vue')
        },
        {
          path: 'hash-analysis',
          name: 'hash-analysis',
          component: () => import('@/views/screen/HashAnalysisView.vue')
        },
        {
          path: 'quality-eval',
          name: 'quality-eval',
          component: () => import('@/views/screen/QualityEvalView.vue')
        },
        {
          path: 'batch-process',
          name: 'batch-process',
          component: () => import('@/views/screen/BatchProcessView.vue')
        },
        {
          path: 'results',
          name: 'results',
          component: () => import('@/views/screen/ResultsView.vue')
        }
      ]
    },
    {
      path: '/login',
      name: 'login',
      component: () => import('@/views/LoginView.vue'),
    },
    {
      path: '/:pathMatch(.*)*',
      redirect: '/'
    }
  ],
})

router.beforeEach(async (to, from, next) => {
  const authStore = useAuthStore()
  if (to.meta.requiresAuth && !authStore.isAuthenticated) {
    next({ name: 'login' })
  } else {
    next()
  }
})

export default router