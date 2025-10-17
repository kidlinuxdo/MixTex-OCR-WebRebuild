<template>
  <div class="clipboard-upload-container">
    <!-- 剪贴板区域 -->
    <div 
      class="clipboard-area"
      @paste="handlePaste"
      @dragover="handleDragOver"
      @dragleave="handleDragLeave"
      @drop="handleDrop"
      :class="{ 'dragover': isDragOver }"
    >
      <div class="clipboard-content">
        <el-icon class="clipboard-icon"><DocumentCopy /></el-icon>
        <div class="clipboard-text">
          <h3>📋 剪贴板图片识别</h3>
          <p>按 Ctrl+V 粘贴图片</p>
          <p>或者直接拖拽图片到此区域</p>
        </div>
      </div>
    </div>

    <!-- 格式设置 -->
    <div class="format-settings">
      <el-divider>输出格式设置</el-divider>
      <el-row :gutter="20">
        <el-col :span="12">
          <el-checkbox v-model="useDollars">使用 $ 符号包围行内公式</el-checkbox>
        </el-col>
        <el-col :span="12">
          <el-checkbox v-model="convertAlign">转换align环境为单行公式 $$</el-checkbox>
        </el-col>
      </el-row>
    </div>

    <!-- 隐藏的加载指示器 -->
    <div v-if="isProcessing" style="display: none;">
      <el-progress 
        :percentage="loadingProgress" 
        :stroke-width="8"
        color="#409eff"
        :show-text="false"
      />
    </div>
  </div>
</template>

<script setup>
import { ref, reactive, onMounted, onUnmounted, inject } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { DocumentCopy } from '@element-plus/icons-vue'
import axios from 'axios'

// 响应式数据
const imageUrl = ref('')
const isProcessing = ref(false)
const isDragOver = ref(false)
const loadingProgress = ref(0)
const useDollars = ref(false)
const convertAlign = ref(false)
const currentFile = ref(null)

// API配置
const API_BASE = inject('apiBase', 'http://localhost:8000')
const MODEL_UNAVAILABLE_CODE = 'MODEL_UNAVAILABLE'

const buildBackendErrorMessage = (detail) => {
  if (!detail) {
    return { message: '', code: '' }
  }

  if (typeof detail === 'string') {
    return { message: detail, code: '' }
  }

  const lines = []
  if (detail.message) {
    lines.push(detail.message)
  }
  if (detail.reason) {
    lines.push(`原因：${detail.reason}`)
  }
  if (detail.suggestion) {
    lines.push(`建议：${detail.suggestion}`)
  }

  return {
    message: lines.filter(Boolean).join('\n\n') || detail.toString(),
    code: detail.code || ''
  }
}

// 获取父组件的方法
const addResult = inject('addResult', null)
const showGlobalLoading = inject('showGlobalLoading', null)
const hideGlobalLoading = inject('hideGlobalLoading', null)
const backendHealthy = inject('backendHealthy', null)

// 处理粘贴事件
const handlePaste = async (event) => {
  event.preventDefault()
  const items = event.clipboardData.items
  
  for (let item of items) {
    if (item.type.indexOf('image') !== -1) {
      const file = item.getAsFile()
      if (file) {
        await processImage(file)
      }
    }
  }
}

// 处理拖拽事件
const handleDragOver = (event) => {
  event.preventDefault()
  isDragOver.value = true
}

const handleDragLeave = (event) => {
  event.preventDefault()
  isDragOver.value = false
}

const handleDrop = async (event) => {
  event.preventDefault()
  isDragOver.value = false
  
  const files = event.dataTransfer.files
  if (files.length > 0) {
    await processImage(files[0])
  }
}

// 处理图片
const processImage = async (file) => {
  try {
    // 验证文件类型
    if (!file.type.startsWith('image/')) {
      ElMessage.error('请选择图片文件')
      return
    }

    // 保存文件引用
    currentFile.value = file

    // 显示预览
    const reader = new FileReader()
    reader.onload = (e) => {
      imageUrl.value = e.target.result
    }
    reader.readAsDataURL(file)

    // 自动开始识别
    await recognizeImage(file)
    
  } catch (error) {
    ElMessage.error('处理图片时出错: ' + error.message)
  }
}

// 文件转base64
const fileToBase64 = (file) => {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.readAsDataURL(file)
    reader.onload = () => resolve(reader.result)
    reader.onerror = error => reject(error)
  })
}

// 识别图片
const recognizeImage = async (file) => {
  if (!file) {
    ElMessage.error('请先选择图片')
    return
  }

  isProcessing.value = true
  loadingProgress.value = 0
  
  // 显示全局加载状态
  if (showGlobalLoading) {
    showGlobalLoading('正在识别图片中的数学公式...')
  }

  let progressInterval = null

  try {
    // 模拟进度
    progressInterval = setInterval(() => {
      if (loadingProgress.value < 90) {
        loadingProgress.value += 10
      }
    }, 200)

    // 转换为base64
    const base64Data = await fileToBase64(file)
    
    // 发送到API
    const formData = new FormData()
    formData.append('image_data', base64Data)
    formData.append('use_dollars', useDollars.value)
    formData.append('convert_align', convertAlign.value)

    const response = await axios.post(`${API_BASE}/predict_clipboard`, formData, {
      headers: {
        'Content-Type': 'multipart/form-data'
      }
    })

    loadingProgress.value = 100

    if (response.data.success) {
      const result = response.data.latex
      ElMessage.success('识别成功')

      if (backendHealthy) {
        backendHealthy.value = true
      }
      
      // 添加到父组件的结果列表
      if (addResult) {
        addResult(imageUrl.value, result)
      }
    } else {
      const fallbackMessage = response.data.message || '识别失败'
      ElMessage.error(fallbackMessage)
    }
    
  } catch (error) {
    console.error('Recognition request failed', error)
    const detail = error?.response?.data?.detail
    const { message, code } = buildBackendErrorMessage(detail)

    if (code === MODEL_UNAVAILABLE_CODE) {
      if (backendHealthy) {
        backendHealthy.value = false
      }
      const displayMessage = message || 'MixTeX 模型当前不可用。'
      await ElMessageBox.alert(displayMessage, '模型不可用', { type: 'error' })
    } else {
      const fallback = message || error.message || '请求失败'
      ElMessage.error(`请求失败: ${fallback}`)
    }
  } finally {
    if (progressInterval) {
      clearInterval(progressInterval)
    }

    isProcessing.value = false
    loadingProgress.value = 0
    
    // 隐藏全局加载状态
    if (hideGlobalLoading) {
      hideGlobalLoading()
    }
  }
}

// 重新识别
const reRecognize = async () => {
  if (currentFile.value) {
    await recognizeImage(currentFile.value)
  } else {
    ElMessage.warning('没有可重新识别的图片')
  }
}

// 清除图片函数已删除

// 全局粘贴监听
const handleGlobalPaste = async (event) => {
  // 检查是否在剪贴板区域内
  const clipboardArea = document.querySelector('.clipboard-area')
  if (clipboardArea && clipboardArea.contains(event.target)) {
    return // 让局部处理函数处理
  }
  
  // 全局粘贴处理
  const items = event.clipboardData.items
  for (let item of items) {
    if (item.type.indexOf('image') !== -1) {
      const file = item.getAsFile()
      if (file) {
        await processImage(file)
      }
    }
  }
}

// 生命周期
onMounted(() => {
  document.addEventListener('paste', handleGlobalPaste)
})

onUnmounted(() => {
  document.removeEventListener('paste', handleGlobalPaste)
})

// 暴露重新识别方法给父组件
defineExpose({
  reRecognize
})
</script>

<style scoped>
.clipboard-upload-container {
  height: 100%;
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.format-settings {
  margin-top: 15px;
  margin-bottom: 5px;
}

.clipboard-area {
  border: 2px dashed #dcdfe6;
  border-radius: 12px;
  padding: 30px;
  text-align: center;
  background-color: #fafafa;
  transition: all 0.3s ease;
  cursor: pointer;
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
}

.clipboard-area:hover {
  border-color: #409eff;
  background-color: #f0f8ff;
}

.clipboard-area.dragover {
  border-color: #409eff;
  background-color: #e3f2fd;
  transform: scale(1.02);
}

.clipboard-content {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 15px;
  max-width: 400px;
}

.clipboard-icon {
  font-size: 36px;
  color: #409eff;
}

.clipboard-text h3 {
  margin: 0 0 8px 0;
  color: #333;
  font-size: 18px;
}

.clipboard-text p {
  margin: 3px 0;
  color: #666;
  font-size: 13px;
}

/* 图片预览和加载状态相关样式已删除 */

/* 响应式设计 */
@media (max-width: 768px) {
  .clipboard-area {
    padding: 20px;
  }
  
  .clipboard-text h3 {
    font-size: 16px;
  }
  
  .clipboard-text p {
    font-size: 12px;
  }
}
</style>