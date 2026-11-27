import { defineStore } from 'pinia'
import { computed, ref } from 'vue'

const STORAGE_KEY = 'screenhash_history_v1'

function loadHistory() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    return raw ? JSON.parse(raw) : []
  } catch {
    return []
  }
}

export const useHistoryStore = defineStore('history', () => {
  const records = ref(loadHistory())

  const recordCount = computed(() => records.value.length)

  function persist() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(records.value))
  }

  function addRecord(record) {
    const id = record.id || (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`)
    records.value.unshift({
      id,
      uploadTime: new Date().toISOString(),
      ...record
    })
    persist()
  }

  function removeRecord(id) {
    records.value = records.value.filter(item => item.id !== id)
    persist()
  }

  function clearRecords() {
    records.value = []
    persist()
  }

  return { records, recordCount, addRecord, removeRecord, clearRecords }
})
