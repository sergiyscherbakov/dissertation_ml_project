import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import Wizard from './wizard/Wizard.tsx'
import { STATIC } from './api'

// онлайн-версія — майстер презентації моделі v9; локальна (webapp/start.cmd) — повний конвеєр аналізу датасетів
createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {STATIC ? <Wizard /> : <App />}
  </StrictMode>,
)
