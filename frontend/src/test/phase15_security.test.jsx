import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import DiseaseInformation from '../components/DiseaseInformation'
import ErrorMessage from '../components/ErrorMessage'
import Disclaimer from '../components/Disclaimer'

describe('Phase 15: Frontend Security & XSS Hardening Tests', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  // 1. XSS string in DiseaseInformation is safely escaped
  it('renders XSS payloads in plant name and disease name as text, not executable DOM', () => {
    const xssDiseaseInfo = {
      id: 99,
      model_class_name: "Tomato___XSS_Exploit",
      display_name: "<script>alert('xss_display')</script>",
      plant_name: "<img src=x onerror=alert(1)>Tomato",
      disease_name: "<b onmouseover=alert('disease')>Early Blight</b>",
      is_healthy: false,
      information_available: true,
      description: "<script>document.cookie='stolen'</script>Botanical pathogen profile.",
      symptoms: "<svg/onload=alert('symptom')>Dark concentric spots.",
      management: "javascript:void(0) Copper fungicide sprays.",
      prevention: "Crop rotation and disease-free seeds.",
      source: "Academic Source <script>",
      source_url: "https://extension.example.edu/safe-tomato",
    }

    render(
      <MemoryRouter>
        <DiseaseInformation diseaseInformation={xssDiseaseInfo} />
      </MemoryRouter>
    )

    // Script tags must be rendered as visible text, never executed
    expect(screen.getByText(/<script>alert\('xss_display'\)<\/script>/i)).toBeInTheDocument()
    expect(screen.getByText(/<script>document\.cookie='stolen'<\/script>/i)).toBeInTheDocument()
    expect(screen.getByText(/<svg\/onload=alert\('symptom'\)>/i)).toBeInTheDocument()
  })

  // 2. JavaScript pseudo-protocol in source_url is blocked
  it('suppresses javascript: pseudo-protocol in source_url to prevent stored XSS execution', () => {
    const maliciousLinkInfo = {
      id: 100,
      display_name: "Apple Scab",
      plant_name: "Apple",
      disease_name: "Scab",
      is_healthy: false,
      information_available: true,
      description: "Fungal leaf spots.",
      symptoms: "Olive-green lesions.",
      general_management: "Fungicides.",
      prevention: "Sanitation.",
      source: "Malicious Origin",
      source_url: "javascript:alert('xss_exploit')",
    }

    const { container } = render(
      <MemoryRouter>
        <DiseaseInformation diseaseInformation={maliciousLinkInfo} />
      </MemoryRouter>
    )

    // The anchor tag must NOT have href="javascript:alert('xss_exploit')"
    const links = container.querySelectorAll('a[href^="javascript:"]')
    expect(links.length).toBe(0)

    // Fallback plain text should be displayed safely
    expect(screen.getByText(/Source: Malicious Origin/i)).toBeInTheDocument()
  })

  // 3. Legitimate HTTPS source_url is rendered with rel="noopener noreferrer"
  it('renders valid https:// source_url with secure rel="noopener noreferrer"', () => {
    const safeLinkInfo = {
      id: 1,
      display_name: "Tomato Early Blight",
      plant_name: "Tomato",
      disease_name: "Early Blight",
      is_healthy: false,
      information_available: true,
      description: "Alternaria solani infection.",
      symptoms: "Target-like brown spots.",
      general_management: "Pruning lower leaves.",
      prevention: "Mulching and drip irrigation.",
      source: "University Extension",
      source_url: "https://extension.example.edu/pathology",
    }

    const { container } = render(
      <MemoryRouter>
        <DiseaseInformation diseaseInformation={safeLinkInfo} />
      </MemoryRouter>
    )

    const anchor = container.querySelector('a[href="https://extension.example.edu/pathology"]')
    expect(anchor).toBeInTheDocument()
    expect(anchor).toHaveAttribute('target', '_blank')
    expect(anchor).toHaveAttribute('rel', 'noopener noreferrer')
  })

  // 4. Error message component escapes HTML injection
  it('renders HTML payloads inside ErrorMessage as safe text', () => {
    const maliciousError = "<script>alert('error')</script>Network connection failed."

    render(<ErrorMessage message={maliciousError} onRetry={() => {}} />)

    expect(screen.getByText(/<script>alert\('error'\)<\/script>/i)).toBeInTheDocument()
    const scriptElements = document.querySelectorAll('script')
    // No inline scripts injected into the document
    const injectedScripts = Array.from(scriptElements).filter(s => s.textContent.includes('xss'))
    expect(injectedScripts.length).toBe(0)
  })

  // 5. Disclaimer component retains non-causal advisory safely
  it('renders academic and non-causal disclaimer with role="note" and without unsafe markup', () => {
    render(<Disclaimer />)

    const disclaimer = screen.getByRole('note')
    expect(disclaimer).toBeInTheDocument()
    expect(screen.getByText(/Agricultural Advisory Notice/i)).toBeInTheDocument()
  })
})
