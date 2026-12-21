import { api } from '../../api'
import { t } from '../../i18n.svelte'
import type { VoiceRuntimeStatus } from '../../types'
import {
  computeRmsLevel, detectSpeechLangTag, downsampleFloat32,
  encodePcm16WavBase64, extractReadySentences,
} from './voiceHelpers'

const KEY = 'sytra-chat-voice-prefs-v1'
const defaults = { speed: 1, autoSpeakReplies: false, proactiveEnabled: false, proactiveIntervalMins: 5 }
function loadPrefs() {
  try {
    const old = JSON.parse(localStorage.getItem(KEY) || '{}')
    return {
      speed: Number.isFinite(old.speed) ? Math.max(0.65, Math.min(1.6, old.speed)) : 1,
      autoSpeakReplies: Boolean(old.autoSpeakReplies),
      proactiveEnabled: Boolean(old.proactiveEnabled),
      proactiveIntervalMins: Math.max(1, Math.min(120, Number(old.proactiveIntervalMins) || 5)),
    }
  } catch { return { ...defaults } }
}
export const voicePrefs = $state(loadPrefs())
export function saveVoicePrefs() { try { localStorage.setItem(KEY, JSON.stringify(voicePrefs)) } catch { /* storage unavailable */ } }

export const voiceRuntime = $state({
  micState: 'idle' as 'idle' | 'listening' | 'recording' | 'transcribing' | 'error',
  micLevel: 0, liveMode: false, speaking: false, interimText: '', statusNote: '',
  whisperStatus: null as VoiceRuntimeStatus | null,
})

let context: AudioContext | null = null
let stream: MediaStream | null = null
let processor: ScriptProcessorNode | null = null
let sampleRate = 16000
let epoch = 0
let utterance = 0
let chunks: Float32Array[] = []
let preRoll: Float32Array[] = []
let speechMs = 0
let lastVoice = 0
let touched = false
let noiseFloor = 0.003
let partialAt = 0
let detectedLanguage = 'auto'
let partialBusy = false
let finalQueue = Promise.resolve()
let finalPending = 0
let transcriptHandler: ((text: string, autoSend: boolean) => void) | null = null
let onBargeIn: (() => void) | null = null
let setupPoll: ReturnType<typeof setInterval> | null = null
let captureStarting: number | null = null
let speechEpoch = 0
let speechQueue: string[] = []
let speechActive = false
let finishSpeech: (() => void) | null = null
let streamBuffer = ''
let streamLength = 0

export async function refreshWhisperStatus() {
  try {
    const status = await api.voiceStatus()
    voiceRuntime.whisperStatus = status
    return status
  } catch { return null }
}

export async function startWhisperSetup() {
  if (setupPoll) return
  try {
    voiceRuntime.statusNote = t('chat.installingVoice')
    const status = await api.setupWhisperVoice()
    voiceRuntime.whisperStatus = status
    if (status.error) { voiceRuntime.statusNote = status.error; return }
    if (status.server_running && status.whisper_model_ready) {
      voiceRuntime.statusNote = t('chat.voiceReady')
      return
    }
    setupPoll = setInterval(async () => {
      const latest = await refreshWhisperStatus()
      if (!latest) return
      voiceRuntime.statusNote = latest.error || latest.message || voiceRuntime.statusNote
      if (!latest.installing && (latest.server_running || latest.error)) {
        if (setupPoll) clearInterval(setupPoll)
        setupPoll = null
      }
    }, 700)
  } catch (error) { voiceRuntime.statusNote = String(error) }
}

function combine(parts: Float32Array[]) {
  const samples = new Float32Array(parts.reduce((n, part) => n + part.length, 0))
  let offset = 0
  for (const part of parts) { samples.set(part, offset); offset += part.length }
  return downsampleFloat32(samples, sampleRate, 16000)
}

function resetUtterance() {
  utterance += 1
  chunks = []
  preRoll = []
  speechMs = 0
  touched = false
  partialAt = 0
  detectedLanguage = 'auto'
  voiceRuntime.interimText = ''
}

async function partialTranscript(now: number, captureEpoch: number) {
  if (partialBusy || finalPending || !touched || speechMs < 700 || now - partialAt < 1200) return
  partialAt = now
  const current = utterance
  const samples = combine(chunks)
  partialBusy = true
  try {
    const result = await api.voiceTranscribe(encodePcm16WavBase64(samples, 16000), detectedLanguage, true)
    if (epoch === captureEpoch && utterance === current) {
      voiceRuntime.interimText = result.text.trim()
      if ((result.language_probability ?? 0) >= 0.85 && result.language) detectedLanguage = result.language
    }
  } catch { /* final recognition reports errors */ }
  finally { partialBusy = false }
}

function finishUtterance(autoSend: boolean, captureEpoch: number) {
  const samples = combine(chunks)
  const language = detectedLanguage
  resetUtterance()
  if (samples.length < 3200 || computeRmsLevel(samples) < 0.004) return
  finalPending += 1
  voiceRuntime.micState = 'transcribing'
  finalQueue = finalQueue.catch(() => {}).then(async () => {
    if (captureEpoch !== epoch) return
    try {
      const result = await api.voiceTranscribe(encodePcm16WavBase64(samples, 16000), language, false)
      if (captureEpoch !== epoch) return
      const text = result.text.trim()
      voiceRuntime.statusNote = text ? t('chat.heard', { text, language: result.language || 'local' }) : t('chat.noSpeech')
      if (text) transcriptHandler?.(text, autoSend)
    } catch (error) {
      if (captureEpoch === epoch) {
        voiceRuntime.statusNote = t('chat.whisperError', { error: String(error) })
        voiceRuntime.micState = 'error'
      }
    }
  }).finally(() => {
    finalPending -= 1
    if (captureEpoch === epoch && voiceRuntime.micState !== 'error') {
      voiceRuntime.micState = voiceRuntime.liveMode && processor ? (touched ? 'recording' : 'listening') : 'idle'
    }
  })
}

function releaseMic() {
  processor?.disconnect()
  if (processor) processor.onaudioprocess = null
  processor = null
  if (context) void context.close().catch(() => {})
  context = null
  stream?.getTracks().forEach(track => track.stop())
  stream = null
  voiceRuntime.micLevel = 0
}

async function beginCapture(autoSend: boolean) {
  if (processor || captureStarting) return
  const current = ++epoch
  captureStarting = current
  resetUtterance()
  noiseFloor = 0.003
  try {
    const acquired = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false, channelCount: 1 },
    })
    if (current !== epoch) { acquired.getTracks().forEach(track => track.stop()); return }
    stream = acquired
    context = new AudioContext({ latencyHint: 'interactive' })
    sampleRate = context.sampleRate
    const source = context.createMediaStreamSource(stream)
    // A 1024-frame capture buffer keeps VAD and interruption responsive.
    processor = context.createScriptProcessor(1024, 1, 1)
    const mute = context.createGain()
    mute.gain.value = 0
    processor.connect(mute)
    mute.connect(context.destination)
    source.connect(processor)
    await context.resume()
    if (current !== epoch || !processor) return
    voiceRuntime.micState = autoSend ? 'listening' : 'recording'
    voiceRuntime.statusNote = t('chat.listeningWhisper')
    processor.onaudioprocess = event => {
      if (current !== epoch) return
      const samples = new Float32Array(event.inputBuffer.getChannelData(0))
      const ms = samples.length * 1000 / sampleRate
      const rms = computeRmsLevel(samples)
      voiceRuntime.micLevel = Math.min(100, Math.round(rms * 420))
      const now = performance.now()
      const threshold = Math.max(0.012, noiseFloor * 3.5, voiceRuntime.speaking ? 0.025 : 0)
      const voiced = rms > threshold
      if (!touched) {
        preRoll.push(samples)
        while (preRoll.length * ms > 300) preRoll.shift()
        if (!voiced) noiseFloor = noiseFloor * 0.96 + rms * 0.04
        speechMs = voiced ? speechMs + ms : 0
        if (speechMs >= (voiceRuntime.speaking ? 180 : 90)) {
          touched = true
          chunks = preRoll
          preRoll = []
          lastVoice = now
          voiceRuntime.micState = 'recording'
          if (autoSend) {
            interruptSpeech()
            onBargeIn?.()
          }
        }
        return
      }
      chunks.push(samples)
      if (voiced) { lastVoice = now; speechMs += ms }
      if ((autoSend && now - lastVoice > 500) || chunks.length * ms > 20000) {
        finishUtterance(autoSend, current)
      } else if (voiced) {
        void partialTranscript(now, current)
      }
    }
  } catch (error) {
    if (current === epoch) {
      releaseMic()
      voiceRuntime.liveMode = false
      voiceRuntime.micState = 'error'
      voiceRuntime.statusNote = t('chat.micPermission', { error: String(error) })
    }
  } finally { if (captureStarting === current) captureStarting = null }
}

export function stopMicCapture(finalize = true) {
  captureStarting = null
  releaseMic()
  if (finalize && touched) finishUtterance(false, epoch)
  else { epoch += 1; resetUtterance(); voiceRuntime.micState = 'idle' }
}

export function toggleDictation(callback: (text: string, autoSend: boolean) => void) {
  transcriptHandler = callback
  if (voiceRuntime.liveMode) { stopLiveVoiceChat(); return }
  if (processor || captureStarting) { stopMicCapture(true); return }
  void startWhisperSetup()
  void beginCapture(false)
}

export function startLiveVoiceChat(callback: (text: string, autoSend: boolean) => void, interrupt?: () => void) {
  transcriptHandler = callback
  onBargeIn = interrupt ?? null
  stopMicCapture(false)
  voiceRuntime.liveMode = true
  voicePrefs.autoSpeakReplies = true
  saveVoicePrefs()
  void startWhisperSetup()
  void beginCapture(true)
}

export function stopLiveVoiceChat() {
  voiceRuntime.liveMode = false
  stopMicCapture(false)
  interruptSpeech()
  if (setupPoll) { clearInterval(setupPoll); setupPoll = null }
  voiceRuntime.statusNote = t('chat.liveStopped')
}

export function resetStreamingSpeechTracker() { streamBuffer = ''; streamLength = 0 }
export function pushStreamingSpeechText(text: string) {
  if (!voicePrefs.autoSpeakReplies && !voiceRuntime.liveMode) return
  streamBuffer += text.slice(streamLength)
  streamLength = text.length
  const result = extractReadySentences(streamBuffer, false)
  streamBuffer = result.remainder
  speechQueue.push(...result.sentences)
  void drainSpeech()
}
export function flushStreamingSpeechText() {
  if (voicePrefs.autoSpeakReplies || voiceRuntime.liveMode) {
    speechQueue.push(...extractReadySentences(streamBuffer, true).sentences)
    void drainSpeech()
  }
  resetStreamingSpeechTracker()
}
export function speakFullText(text: string) {
  interruptSpeech()
  speechQueue.push(...extractReadySentences(text, true).sentences)
  void drainSpeech()
}
export function interruptSpeech() {
  speechEpoch += 1
  speechQueue = []
  streamBuffer = ''
  finishSpeech?.()
  try { window.speechSynthesis?.cancel() } catch { /* no system voice */ }
  voiceRuntime.speaking = false
}

function speak(text: string, current: number): Promise<void> {
  return new Promise(resolve => {
    if (current !== speechEpoch || !window.speechSynthesis) { resolve(); return }
    const language = detectSpeechLangTag(text)
    const voices = window.speechSynthesis.getVoices().filter(voice => voice.localService)
    const voice = voices.find(v => v.lang.toLowerCase() === language.toLowerCase())
      ?? voices.find(v => v.lang.toLowerCase().startsWith(language.slice(0, 2)))
      ?? voices.find(v => v.default) ?? voices[0]
    if (!voice) { voiceRuntime.statusNote = t('chat.localVoiceUnavailable'); resolve(); return }
    const message = new SpeechSynthesisUtterance(text)
    message.voice = voice
    message.lang = voice.lang
    message.rate = voicePrefs.speed
    finishSpeech = resolve
    message.onend = message.onerror = () => { finishSpeech = null; resolve() }
    try { window.speechSynthesis.speak(message) } catch { finishSpeech = null; resolve() }
  })
}

async function drainSpeech() {
  if (speechActive || !speechQueue.length) return
  speechActive = true
  const current = speechEpoch
  voiceRuntime.speaking = true
  try {
    while (speechQueue.length && current === speechEpoch) await speak(speechQueue.shift()!, current)
  } finally {
    speechActive = false
    if (current === speechEpoch) voiceRuntime.speaking = false
    if (speechQueue.length) void drainSpeech()
  }
}
