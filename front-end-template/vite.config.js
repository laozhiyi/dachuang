import { fileURLToPath, URL } from 'node:url';
import { defineConfig, loadEnv } from 'vite';
import vue from '@vitejs/plugin-vue';
import tailwindcss from 'tailwindcss';
import autoprefixer from 'autoprefixer';

export default defineConfig(({ mode }) => {
  // 加载环境变量
  const env = loadEnv(mode, process.cwd(), '');

  const apiProxy = {
    '/api': {
      target: env.IQA_BACKEND_URL || 'http://127.0.0.1:5000',
      changeOrigin: true,
    },
  };

  return {
    // 配置 PostCSS 插件，包括 TailwindCSS 和 Autoprefixer
    css: {
      postcss: {
        plugins: [
          tailwindcss, // 使用导入的 tailwindcss
          autoprefixer, // 使用导入的 autoprefixer
        ],
      },
    },
    plugins: [
      vue(),
    ],
    resolve: {
      alias: {
        // 设置路径别名 '@' 指向 'src' 文件夹
        '@': fileURLToPath(new URL('./src', import.meta.url)),
      },
    },
    server: {
      // 设置开发服务器的端口等配置（根据需要可以进行修改）
      port: 3000,
      open: true, // 启动时自动打开浏览器
      // 配置代理，将 /api 请求转发到后端服务器
      proxy: apiProxy,
    },
    preview: {
      proxy: apiProxy,
    },
  };
});
