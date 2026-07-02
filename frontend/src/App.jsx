import { useState, useRef, useEffect } from 'react'
import './App.css'

function App() {
  const [isRecording, setIsRecording] = useState(false)
  const [transcript, setTranscript] = useState('')
  const [wsStatus, setWsStatus] = useState('Connecting...')
  
  const streamRef = useRef(null)
  const audioContextRef = useRef(null)
  const processorRef = useRef(null)
  const webSocket = useRef(null)

  useEffect(() => {
    const setupWebSocket = () => {
      webSocket.current = new WebSocket('ws://localhost:8000/ws/stream')
      
      webSocket.current.onopen = () => setWsStatus('Connected')
      
      webSocket.current.onmessage = (event) => {
        setTranscript(event.data)
      }
      
      webSocket.current.onclose = () => {
        setWsStatus('Disconnected')
        setTimeout(setupWebSocket, 3000)
      }
    }
    
    setupWebSocket()
    
    return () => {
      if (webSocket.current) {
        webSocket.current.close()
      }
    }
  }, [])

  const toggleRecording = async () => {
    if (isRecording) {
      if (processorRef.current) {
        processorRef.current.disconnect()
      }
      if (audioContextRef.current) {
        audioContextRef.current.close()
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop())
      }
      setIsRecording(false)
    } else {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
        streamRef.current = stream
        
        const AudioContext = window.AudioContext || window.webkitAudioContext
        audioContextRef.current = new AudioContext({ sampleRate: 16000 })
        
        const source = audioContextRef.current.createMediaStreamSource(stream)
        const processor = audioContextRef.current.createScriptProcessor(4096, 1, 1)
        processorRef.current = processor
        
        source.connect(processor)
        processor.connect(audioContextRef.current.destination)
        
        processor.onaudioprocess = (e) => {
          const inputData = e.inputBuffer.getChannelData(0)
          if (webSocket.current && webSocket.current.readyState === WebSocket.OPEN) {
            webSocket.current.send(new Float32Array(inputData))
          }
        }
        
        setIsRecording(true)
      } catch (err) {
        console.error("Error accessing microphone:", err)
        alert("Microphone access denied.")
      }
    }
  }

  const handleReset = () => {
    setTranscript('')
    if (webSocket.current && webSocket.current.readyState === WebSocket.OPEN) {
      webSocket.current.send("RESET")
    }
  }

  return (
    <div className="app-container">
      <header className="header">
        <div className="brand">
          <h1>Nova Translation</h1>
        </div>
        <div className="status-badge">
          <span className={`status-dot ${wsStatus.toLowerCase()}`}></span>
          {wsStatus}
        </div>
      </header>
      
      <main className="main-content">
        <div className="panel left-panel">
          <h2>Audio Input</h2>
          <div className="controls-container">
             <div className="recording-status">
               {isRecording ? "Microphone is active..." : "Microphone is idle"}
             </div>
             <div className="button-group">
               <button 
                  className={`btn-primary ${isRecording ? 'btn-danger' : ''}`}
                  onClick={toggleRecording}
               >
                  {isRecording ? 'Stop Recording' : 'Start Recording'}
               </button>
               <button 
                  className="btn-secondary"
                  onClick={handleReset}
               >
                  Reset
               </button>
             </div>
          </div>
        </div>
        
        <div className="panel right-panel">
          <h2>Live Transcription</h2>
          <div className="transcription-box">
            {transcript ? (
              <p className="transcript-text">{transcript}</p>
            ) : (
              <p className="placeholder-text">The transcribed text will appear here once you start speaking.</p>
            )}
          </div>
        </div>
      </main>
    </div>
  )
}

export default App
