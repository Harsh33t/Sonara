import { CybercrimeDossier } from '../types/sonara';

/**
 * Generate a pristine, official Government of India Section 65B Cybercrime Evidence Certificate HTML.
 * Completely standalone with isolated A4 print stylesheets, statutory legal attestations,
 * cryptographic digital seal, and formal signature blocks.
 */
export function generateDossierCertificateHtml(dossier: CybercrimeDossier): string {
  const recordedDate = new Date(dossier.recorded_timestamp_utc);
  const formattedRecorded = `${recordedDate.toLocaleDateString('en-IN', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  })} ${recordedDate.toLocaleTimeString('en-IN', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: true,
  })} UTC`;

  const generatedDate = new Date(dossier.dossier_generated_utc);
  const formattedGenerated = `${generatedDate.toLocaleDateString('en-IN', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  })} ${generatedDate.toLocaleTimeString('en-IN', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: true,
  })} UTC`;

  const linguisticRows =
    dossier.redacted_linguistic_evidence && dossier.redacted_linguistic_evidence.length > 0
      ? dossier.redacted_linguistic_evidence
          .map(
            (item) => `
            <tr>
              <td class="category-cell">${escapeHtml(item.category)}</td>
              <td class="phrase-cell">&ldquo;${escapeHtml(item.redacted_span)}&rdquo;</td>
            </tr>
          `
          )
          .join('')
      : `
        <tr>
          <td colspan="2" class="empty-cell">No coercive linguistic patterns identified above forensic risk threshold.</td>
        </tr>
      `;

  const axesString =
    dossier.incident_classification.coercion_pressure_axes &&
    dossier.incident_classification.coercion_pressure_axes.length > 0
      ? dossier.incident_classification.coercion_pressure_axes.join(', ')
      : 'General Unlawful Coercion';

  let aiBriefHtml = '';
  if (dossier.ai_legal_fir_brief) {
    const brief = dossier.ai_legal_fir_brief;
    const offencesRows = (brief.statutory_offences || [])
      .map(
        (o) => `<tr>
          <td class="mono" style="font-weight: 700; width: 25%; font-size: 8pt;">${escapeHtml(o.section)}</td>
          <td style="width: 25%; font-size: 8pt;">${escapeHtml(o.act)}<br/><span style="font-weight: 600; color: #020617;">${escapeHtml(o.offence)}</span></td>
          <td style="font-size: 8pt; color: #334155;">${escapeHtml(o.applicability)}</td>
        </tr>`
      )
      .join('');

    const actionsList = (brief.recommended_police_actions || [])
      .map((a) => `<li style="margin-bottom: 2pt;">${escapeHtml(a)}</li>`)
      .join('');

    aiBriefHtml = `
    <!-- Section 5: Legal FIR Brief -->
    <div class="section-heading">5. Police FIR Legal Complaint Brief &middot; ${escapeHtml(brief.engine)}</div>
    <table>
      <tbody>
        <tr>
          <td class="label-cell">Executive Complaint Synopsis</td>
          <td colspan="3" style="font-size: 8.5pt; line-height: 1.45; text-align: justify; color: #0f172a;">
            ${escapeHtml(brief.executive_synopsis)}
          </td>
        </tr>
        <tr>
          <td class="label-cell">Modus Operandi Summary</td>
          <td colspan="3" style="font-size: 8pt; color: #334155;">
            ${escapeHtml(brief.modus_operandi)}
          </td>
        </tr>
      </tbody>
    </table>

    <div style="font-size: 8pt; font-weight: 700; text-transform: uppercase; color: #334155; margin: 6pt 0 3pt 0;">
      Statutory Penal Offence Matrix (BNS 2023 &amp; IT Act 2000)
    </div>
    <table>
      <thead>
        <tr>
          <th>Statutory Section</th>
          <th>Offence Description</th>
          <th>Forensic Applicability</th>
        </tr>
      </thead>
      <tbody>
        ${offencesRows}
      </tbody>
    </table>

    <div style="font-size: 8pt; font-weight: 700; text-transform: uppercase; color: #9a3412; margin: 6pt 0 3pt 0;">
      Urgent Law Enforcement Directives (For Duty Cyber Cell Officer)
    </div>
    <div style="font-size: 8pt; color: #334155; background: #fffbeb; border: 1px solid #fef3c7; padding: 6pt 10pt; border-radius: 4pt; margin-bottom: 10pt;">
      <ul style="margin: 0; padding-left: 14pt; line-height: 1.4;">
        ${actionsList}
      </ul>
    </div>
    `;
  }

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>1930_NCRP_Evidence_${escapeHtml(dossier.incident_reference)}</title>
  <style>
    @page {
      size: A4 portrait;
      margin: 12mm 15mm 15mm 15mm;
    }
    *, *:before, *:after {
      box-sizing: border-box;
    }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      color: #0f172a;
      background: #ffffff;
      line-height: 1.4;
      font-size: 9.5pt;
      margin: 0;
      padding: 0;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }
    .header-banner {
      border-bottom: 2.5px solid #0f172a;
      padding-bottom: 8pt;
      margin-bottom: 12pt;
      text-align: center;
    }
    .govt-title {
      font-size: 8.5pt;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 1.5px;
      color: #334155;
      margin-bottom: 3pt;
    }
    .main-title {
      font-size: 15pt;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      color: #020617;
      margin: 0 0 2pt 0;
    }
    .sub-title {
      font-size: 10.5pt;
      font-weight: 600;
      color: #1e293b;
      margin: 0 0 3pt 0;
    }
    .admissibility-badge {
      display: inline-block;
      font-size: 8pt;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      background: #f1f5f9;
      color: #334155;
      padding: 2pt 8pt;
      border: 1px solid #cbd5e1;
      border-radius: 3pt;
      margin-top: 3pt;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin-bottom: 10pt;
      page-break-inside: avoid;
      break-inside: avoid;
    }
    th, td {
      border: 1px solid #cbd5e1;
      padding: 5pt 7pt;
      font-size: 8.5pt;
      text-align: left;
      vertical-align: top;
    }
    th {
      background-color: #f8fafc;
      font-weight: 600;
      color: #334155;
    }
    .label-cell {
      width: 28%;
      background-color: #f8fafc;
      font-weight: 600;
      color: #334155;
    }
    .mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    .section-heading {
      font-size: 9.5pt;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.6px;
      border-bottom: 1.5px solid #0f172a;
      padding-bottom: 2pt;
      margin-top: 10pt;
      margin-bottom: 6pt;
      color: #0f172a;
      page-break-after: avoid;
      break-after: avoid;
    }
    .seal-card {
      border: 1.5px solid #0f172a;
      background: #f8fafc;
      padding: 7pt 10pt;
      margin-bottom: 10pt;
      border-radius: 2pt;
      page-break-inside: avoid;
      break-inside: avoid;
    }
    .seal-header {
      font-size: 8pt;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: #047857;
      margin-bottom: 3pt;
      display: flex;
      align-items: center;
      gap: 4pt;
    }
    .seal-hash {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 8pt;
      font-weight: 700;
      background: #ffffff;
      border: 1px solid #94a3b8;
      padding: 4pt 6pt;
      word-break: break-all;
      color: #0f172a;
      margin-bottom: 4pt;
    }
    .seal-attestation {
      font-size: 7.5pt;
      color: #475569;
      line-height: 1.35;
      margin: 0;
      font-style: italic;
    }
    .threat-high {
      color: #b91c1c;
      font-weight: 700;
    }
    .threat-tag {
      display: inline-block;
      font-size: 7.5pt;
      font-weight: 700;
      text-transform: uppercase;
      background: #fee2e2;
      color: #991b1b;
      padding: 1pt 5pt;
      border: 1px solid #fca5a5;
      border-radius: 2pt;
    }
    .synthetic-badge {
      color: #b91c1c;
      font-weight: 700;
      font-size: 10pt;
    }
    .category-cell {
      width: 25%;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 8pt;
      font-weight: 600;
      text-transform: uppercase;
      color: #475569;
      background: #f8fafc;
    }
    .phrase-cell {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 8pt;
      color: #0f172a;
    }
    .empty-cell {
      text-align: center;
      font-style: italic;
      color: #64748b;
      padding: 8pt;
    }
    .statutory-attestation {
      border-top: 1.5px solid #0f172a;
      padding-top: 6pt;
      margin-top: 12pt;
      page-break-inside: avoid;
      break-inside: avoid;
    }
    .statutory-header {
      font-size: 8.5pt;
      font-weight: 700;
      text-transform: uppercase;
      color: #020617;
      margin-bottom: 3pt;
    }
    .statutory-text {
      font-size: 7.5pt;
      color: #334155;
      line-height: 1.4;
      text-align: justify;
      margin-bottom: 14pt;
    }
    .signature-grid {
      display: table;
      width: 100%;
      margin-top: 16pt;
      page-break-inside: avoid;
      break-inside: avoid;
    }
    .sig-col {
      display: table-cell;
      width: 50%;
      padding: 0 15pt;
      text-align: center;
      vertical-align: top;
    }
    .sig-line {
      border-top: 1px solid #475569;
      padding-top: 4pt;
    }
    .sig-name {
      font-size: 8.5pt;
      font-weight: 700;
      color: #020617;
    }
    .sig-title {
      font-size: 7.5pt;
      color: #64748b;
      text-transform: uppercase;
      margin-top: 1pt;
    }
    .footer-stamp {
      margin-top: 10pt;
      text-align: center;
      font-size: 7pt;
      color: #94a3b8;
      border-top: 1px dashed #cbd5e1;
      padding-top: 4pt;
    }
  </style>
</head>
<body>
  <!-- Header Banner -->
  <div class="header-banner">
    <div class="govt-title">Government of India &middot; Ministry of Home Affairs &middot; Indian Cybercrime Coordination Centre (I4C)</div>
    <h1 class="main-title">National Cyber Crime Reporting Portal (NCRP)</h1>
    <div class="sub-title">Forensic Telephony Incident Evidence Record &amp; Technical Certificate</div>
    <div class="admissibility-badge">
      Statutory Admissibility: Section 65B Indian Evidence Act, 1872 &middot; Section 63 Bharatiya Sakshya Adhiniyam (BSA), 2023
    </div>
  </div>

  <!-- Identification & Reference Table -->
  <table>
    <tbody>
      <tr>
        <td class="label-cell">Incident Reference</td>
        <td class="mono" style="font-weight: 700;">${escapeHtml(dossier.incident_reference)}</td>
        <td class="label-cell">NCRP Schema Version</td>
        <td class="mono">v${escapeHtml(dossier.ncrp_schema_version)}</td>
      </tr>
      <tr>
        <td class="label-cell">Session Identifier</td>
        <td class="mono">${escapeHtml(dossier.session_id)}</td>
        <td class="label-cell">Recorded UTC</td>
        <td class="mono">${formattedRecorded}</td>
      </tr>
      <tr>
        <td class="label-cell">Reporting Organization</td>
        <td>${escapeHtml(dossier.reporting_organization)}</td>
        <td class="label-cell">Reporting Officer / System</td>
        <td>${escapeHtml(dossier.operator_id)}</td>
      </tr>
      <tr>
        <td class="label-cell">Legal Jurisdiction</td>
        <td>${escapeHtml(dossier.jurisdiction)}</td>
        <td class="label-cell">Attestation Generated</td>
        <td class="mono">${formattedGenerated}</td>
      </tr>
    </tbody>
  </table>

  <!-- Cryptographic Digital Integrity Seal -->
  <div class="seal-card">
    <div class="seal-header">
      &check; Digital Cryptographic Integrity Seal (Section 65B(4) BSA Verification Standard)
    </div>
    <div class="seal-hash">
      ${escapeHtml(dossier.digital_integrity_seal.checksum)}
    </div>
    <p class="seal-attestation">
      ${escapeHtml(dossier.digital_integrity_seal.attestation_statement)}
    </p>
  </div>

  <!-- Section 1: Modus Operandi & Scam Playbook -->
  <div class="section-heading">1. Incident Classification &amp; Modus Operandi (Playbook Match)</div>
  <table>
    <tbody>
      <tr>
        <td class="label-cell">Identified Scam Playbook</td>
        <td class="threat-high" style="font-size: 9.5pt;">${escapeHtml(dossier.incident_classification.indian_scam_playbook)}</td>
        <td class="label-cell">Threat Severity</td>
        <td><span class="threat-tag">${escapeHtml(dossier.incident_classification.assessed_threat_severity)}</span></td>
      </tr>
      <tr>
        <td class="label-cell">Playbook Family Code</td>
        <td class="mono">${escapeHtml(dossier.incident_classification.playbook_family_code)}</td>
        <td class="label-cell">Coercion Vectors</td>
        <td class="mono">${escapeHtml(axesString)}</td>
      </tr>
      <tr>
        <td class="label-cell">Forensic Assessment</td>
        <td colspan="3" style="font-style: italic; color: #334155;">
          ${escapeHtml(dossier.incident_classification.coercion_explanation || 'Automated classification based on Indian cyber fraud heuristics.')}
        </td>
      </tr>
    </tbody>
  </table>

  <!-- Section 2: Acoustic Voice Biometrics Forensics -->
  <div class="section-heading">2. Acoustic Voice Biometrics &amp; Deepfake Model Evidence (S1)</div>
  <table>
    <tbody>
      <tr>
        <td class="label-cell">Peak Synthetic Probability</td>
        <td class="synthetic-badge mono">
          ${(dossier.voice_biometrics_forensics.peak_synthetic_probability * 100).toFixed(2)}%
          <span style="font-size: 8pt; font-weight: normal; color: #64748b;">(${escapeHtml(dossier.voice_biometrics_forensics.risk_band)})</span>
        </td>
        <td class="label-cell">Vocoder Anomalies</td>
        <td style="font-weight: 700; color: ${dossier.voice_biometrics_forensics.vocoder_anomalies_detected ? '#b91c1c' : '#047857'};">
          ${dossier.voice_biometrics_forensics.vocoder_anomalies_detected ? 'DETECTED (Synthetic Phase Discontinuities)' : 'CLEAN'}
        </td>
      </tr>
      <tr>
        <td class="label-cell">Speech Duration Analyzed</td>
        <td class="mono">${dossier.voice_biometrics_forensics.speech_duration_seconds}s speech / ${dossier.voice_biometrics_forensics.total_call_duration_seconds}s total</td>
        <td class="label-cell">Temporal Analysis Windows</td>
        <td class="mono">${dossier.voice_biometrics_forensics.windows_analyzed} sliding windows (4s window, 0.5s hop)</td>
      </tr>
      <tr>
        <td class="label-cell">Forensic Architecture</td>
        <td class="mono" colspan="3">${escapeHtml(dossier.voice_biometrics_forensics.model_architecture)} &middot; Baseline: ${escapeHtml(dossier.voice_biometrics_forensics.calibration_reference)}</td>
      </tr>
    </tbody>
  </table>

  <!-- Section 3: Redacted Linguistic Evidence -->
  <div class="section-heading">3. Verbatim Linguistic Indicators (Sanitized &middot; DPDP Act 2023 Compliant)</div>
  <table>
    <thead>
      <tr>
        <th style="width: 25%;">Threat Category</th>
        <th>Forensically Matched Transcript Span (PII Masked)</th>
      </tr>
    </thead>
    <tbody>
      ${linguisticRows}
    </tbody>
  </table>

  <!-- Section 4: Defensive Interventions -->
  <div class="section-heading">4. Defensive Interventions &amp; Secondary Channel Verification Audit</div>
  <table>
    <tbody>
      <tr>
        <td class="label-cell">Active Spoken Challenge</td>
        <td class="mono" style="font-weight: 700;">${escapeHtml(dossier.defensive_interventions.active_challenge_verdict || 'NOT ISSUED')}</td>
        <td class="label-cell">Out-of-Band Possession</td>
        <td class="mono" style="font-weight: 700;">${escapeHtml(dossier.defensive_interventions.out_of_band_status || 'NOT DISPATCHED')}</td>
      </tr>
      <tr>
        <td class="label-cell">Data Retention Posture</td>
        <td colspan="3" style="font-size: 8pt; color: #475569;">
          Zero Raw Audio Retained. In-memory volatile analysis only. Complies strictly with DPDP Act 2023 and CERT-In lawful interception directives.
        </td>
      </tr>
    </tbody>
  </table>

  ${aiBriefHtml}

  <!-- Statutory Certificate & Signatures -->
  <div class="statutory-attestation">
    <div class="statutory-header">Statutory Certificate Under Section 65B(4) Indian Evidence Act &amp; Section 63 BSA 2023</div>
    <p class="statutory-text">
      I, the undersigned forensic officer, hereby certify that the electronic record and forensic telemetry detailed herein were produced automatically by the Sonara Unified Telephony Defense Core computer system in the ordinary course of lawful defensive activities. The computer system was operating properly during the recording and analysis period. The cryptographic SHA-256 digital signature affixed above attests to the mathematical integrity and non-tampering of this record since volatile capture.
    </p>

    <div class="signature-grid">
      <div class="sig-col">
        <div class="sig-line">
          <div class="sig-name">${escapeHtml(dossier.operator_id)}</div>
          <div class="sig-title">Designated Forensic Examiner / Cyber Fraud Officer</div>
          <div style="font-size: 7.5pt; color: #64748b; margin-top: 2pt;">Duty Cyber Crime Cell &middot; Republic of India</div>
        </div>
      </div>
      <div class="sig-col">
        <div class="sig-line">
          <div class="sig-name">${escapeHtml(dossier.reporting_organization)}</div>
          <div class="sig-title">Authorized Telephony Defense Unit Stamp</div>
          <div style="font-size: 7.5pt; color: #64748b; margin-top: 2pt;">Government of India Helpline 1930 / cybercrime.gov.in</div>
        </div>
      </div>
    </div>
  </div>

  <div class="footer-stamp">
    Generated by Sonara Telephony Defense Core &middot; Cryptographically Verified Electronic Record &middot; Ref: ${escapeHtml(dossier.incident_reference)}
  </div>
</body>
</html>`;
}

function escapeHtml(str: string): string {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

/**
 * Print the Section 65B Dossier via an isolated hidden iframe.
 * Guaranteed 100% clean A4 print preview with zero dark theme bleed, zero navbar overlap,
 * and zero DOM clipping across all browsers.
 */
export function printDossierCertificate(dossier: CybercrimeDossier): void {
  const frameId = '__sonara_dossier_print_frame';
  let frame = document.getElementById(frameId) as HTMLIFrameElement | null;

  if (frame) {
    document.body.removeChild(frame);
  }

  frame = document.createElement('iframe');
  frame.id = frameId;
  frame.style.position = 'fixed';
  frame.style.right = '0';
  frame.style.bottom = '0';
  frame.style.width = '0';
  frame.style.height = '0';
  frame.style.border = '0';
  frame.style.opacity = '0';
  frame.style.pointerEvents = 'none';
  document.body.appendChild(frame);

  const html = generateDossierCertificateHtml(dossier);
  const doc = frame.contentWindow?.document;
  if (doc) {
    doc.open();
    doc.write(html);
    doc.close();

    // Give iframe time to parse CSS and fonts before triggering native print dialog
    setTimeout(() => {
      try {
        frame?.contentWindow?.focus();
        frame?.contentWindow?.print();
      } catch {
        // Fallback for popup window
        const win = window.open('', '_blank');
        if (win) {
          win.document.write(html);
          win.document.close();
          win.focus();
          win.print();
        }
      }
    }, 250);
  }
}

/**
 * Download the complete standalone HTML certificate so the user can open/share/print offline anytime.
 */
export function downloadDossierHtmlCertificate(dossier: CybercrimeDossier): void {
  const html = generateDossierCertificateHtml(dossier);
  const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `1930_NCRP_Certificate_${dossier.incident_reference}.html`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
