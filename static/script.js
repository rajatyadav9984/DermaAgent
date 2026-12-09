// ============================================================
// DermaAgent - Frontend API Integration & Multimodal Screening UI
// ============================================================

document.addEventListener('DOMContentLoaded', () => {
    const uploadArea = document.getElementById('uploadArea');
    const imageInput = document.getElementById('imageInput');
    const cameraInput = document.getElementById('cameraInput');
    const computerUploadBtn = document.getElementById('computerUploadBtn');
    const cameraUploadBtn = document.getElementById('cameraUploadBtn');

    const previewContainer = document.getElementById('previewContainer');
    const imagePreview = document.getElementById('imagePreview');
    const removeImageBtn = document.getElementById('removeImage');
    const changeImageBtn = document.getElementById('changeImageBtn');
    const previewSourceTag = document.getElementById('previewSourceTag');
    const previewFileInfo = document.getElementById('previewFileInfo');

    // Live Camera Modal Elements
    const cameraModal = document.getElementById('cameraModal');
    const closeCameraBtn = document.getElementById('closeCameraBtn');
    const cancelCameraBtn = document.getElementById('cancelCameraBtn');
    const cameraVideo = document.getElementById('cameraVideo');
    const cameraCanvas = document.getElementById('cameraCanvas');
    const cameraSnapshotPreview = document.getElementById('cameraSnapshotPreview');
    const cameraReticle = document.getElementById('cameraReticle');
    const cameraGuidance = document.getElementById('cameraGuidance');
    const cameraFlash = document.getElementById('cameraFlash');
    const cameraStreamControls = document.getElementById('cameraStreamControls');
    const cameraReviewControls = document.getElementById('cameraReviewControls');
    const flipCameraBtn = document.getElementById('flipCameraBtn');
    const shutterBtn = document.getElementById('shutterBtn');
    const retakePhotoBtn = document.getElementById('retakePhotoBtn');
    const usePhotoBtn = document.getElementById('usePhotoBtn');

    let activeStream = null;
    let currentFacingMode = 'environment';
    let selectedFile = null;
    let lastScreeningId = null;
    let lastPredictedDisease = null;

    const analyzeBtn = document.getElementById('analyzeBtn') || document.getElementById('analyzeButton');
    const resultsSection = document.getElementById('resultsSection');

    const durationInput = document.getElementById('durationInput');
    const bodyAreaInput = document.getElementById('bodyAreaInput');
    const descriptionInput = document.getElementById('descriptionInput');

    const predictionDisease = document.getElementById('predictionDisease');
    const predictionConfidence = document.getElementById('predictionConfidence');
    const multimodalAlignmentEl = document.getElementById('multimodalAlignment');
    const uncertaintyLevel = document.getElementById('uncertaintyLevel');
    const reliabilityAdvisory = document.getElementById('reliabilityAdvisory') || document.getElementById('medicalAdvisory');
    const top3Container = document.getElementById('top3Container') || document.getElementById('top3Predictions');
    const gradcamImage = document.getElementById('gradcamImage');

    const explanationSummary = document.getElementById('explanationSummary');
    const explanationLimitations = document.getElementById('explanationLimitations');
    const ragContainer = document.getElementById('ragContainer');
    const qaInput = document.getElementById('qaInput');
    const askRagBtn = document.getElementById('askRagBtn');
    const qaResponseBox = document.getElementById('qaResponseBox');
    const followupActions = document.getElementById('followupActions');
    const submitFollowupBtn = document.getElementById('submitFollowupBtn');

    const historyList = document.getElementById('historyList');
    const historyStorageInfo = document.getElementById('historyStorageInfo');
    const refreshHistoryBtn = document.getElementById('refreshHistoryBtn');

    const modelSelect = document.getElementById('modelSelect');
    const activeModelBadge = document.getElementById('activeModelBadge');

    const DISEASE_NAMES = {
        "akiec": "Actinic Keratosis / Bowen's Disease",
        "bcc": "Basal Cell Carcinoma",
        "bkl": "Benign Keratosis",
        "df": "Dermatofibroma",
        "mel": "Melanoma",
        "nv": "Melanocytic Nevi (Mole)",
        "vasc": "Vascular Lesion"
    };

    const DISEASE_CATEGORIES = {
        "mel": { name: "Malignant", badgeClass: "badge-malignant" },
        "bcc": { name: "Malignant", badgeClass: "badge-malignant" },
        "akiec": { name: "Pre-cancerous", badgeClass: "badge-precancerous" },
        "nv": { name: "Benign", badgeClass: "badge-benign" },
        "bkl": { name: "Benign", badgeClass: "badge-benign" },
        "df": { name: "Benign", badgeClass: "badge-benign" },
        "vasc": { name: "Benign", badgeClass: "badge-benign" }
    };

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text == null ? '' : String(text);
        return div.innerHTML;
    }

    // Device File Upload Handler
    if (computerUploadBtn && imageInput) {
        computerUploadBtn.addEventListener('click', (e) => {
            e.preventDefault();
            e.stopPropagation();
            imageInput.click();
        });
    }

    // Live Camera Scanner
    if (cameraUploadBtn) {
        cameraUploadBtn.addEventListener('click', (e) => {
            e.preventDefault();
            e.stopPropagation();
            openLiveCamera('environment');
        });
    }

    async function openLiveCamera(facingMode = 'environment') {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            if (cameraInput) cameraInput.click();
            return;
        }

        try {
            if (activeStream) {
                activeStream.getTracks().forEach(track => {
                    try { track.stop(); } catch (err) {}
                });
                activeStream = null;
            }

            currentFacingMode = facingMode;

            if (cameraVideo) {
                cameraVideo.style.display = 'block';
                cameraVideo.classList.toggle('mirrored', currentFacingMode === 'user');
            }
            if (cameraSnapshotPreview) {
                cameraSnapshotPreview.style.display = 'none';
                cameraSnapshotPreview.src = '';
            }
            if (cameraReticle) cameraReticle.style.display = 'block';
            if (cameraGuidance) cameraGuidance.style.display = 'flex';
            if (cameraStreamControls) cameraStreamControls.style.display = 'flex';
            if (cameraReviewControls) cameraReviewControls.style.display = 'none';
            if (cameraModal) cameraModal.style.display = 'flex';

            activeStream = await navigator.mediaDevices.getUserMedia({
                video: {
                    facingMode: { ideal: facingMode },
                    width: { ideal: 1920 },
                    height: { ideal: 1080 }
                },
                audio: false
            });

            if (cameraVideo) {
                cameraVideo.srcObject = activeStream;
                await cameraVideo.play().catch(() => {});
            }
        } catch (error) {
            stopLiveCamera();
            alert('Live camera streaming not available on this browser/permission. Opening system camera...');
            if (cameraInput) cameraInput.click();
        }
    }

    function stopLiveCamera() {
        if (activeStream) {
            activeStream.getTracks().forEach(track => {
                try { track.stop(); } catch (e) {}
            });
            activeStream = null;
        }
        if (cameraVideo) cameraVideo.srcObject = null;
        if (cameraModal) cameraModal.style.display = 'none';
    }

    function capturePhoto() {
        if (!cameraVideo || !cameraCanvas) return;

        if (cameraFlash) {
            cameraFlash.classList.add('flash-active');
            setTimeout(() => cameraFlash.classList.remove('flash-active'), 100);
        }

        const videoW = cameraVideo.videoWidth || 1280;
        const videoH = cameraVideo.videoHeight || 720;

        cameraCanvas.width = videoW;
        cameraCanvas.height = videoH;
        const ctx = cameraCanvas.getContext('2d');

        if (currentFacingMode === 'user') {
            ctx.translate(videoW, 0);
            ctx.scale(-1, 1);
        }
        ctx.drawImage(cameraVideo, 0, 0, videoW, videoH);

        const dataUrl = cameraCanvas.toDataURL('image/jpeg', 0.95);
        if (cameraSnapshotPreview) {
            cameraSnapshotPreview.src = dataUrl;
            cameraSnapshotPreview.style.display = 'block';
        }

        if (cameraVideo) cameraVideo.style.display = 'none';
        if (cameraReticle) cameraReticle.style.display = 'none';
        if (cameraGuidance) cameraGuidance.style.display = 'none';
        if (cameraStreamControls) cameraStreamControls.style.display = 'none';
        if (cameraReviewControls) cameraReviewControls.style.display = 'flex';
    }

    function retakePhoto() {
        if (cameraSnapshotPreview) {
            cameraSnapshotPreview.style.display = 'none';
            cameraSnapshotPreview.src = '';
        }
        if (cameraVideo) cameraVideo.style.display = 'block';
        if (cameraReticle) cameraReticle.style.display = 'block';
        if (cameraGuidance) cameraGuidance.style.display = 'flex';
        if (cameraStreamControls) cameraStreamControls.style.display = 'flex';
        if (cameraReviewControls) cameraReviewControls.style.display = 'none';
    }

    function useCapturedPhoto() {
        if (!cameraCanvas) return;
        cameraCanvas.toBlob((blob) => {
            if (!blob) {
                alert('Could not process camera image.');
                return;
            }
            const timestamp = Date.now();
            const capturedFile = new File([blob], `live_skin_lesion_${timestamp}.jpg`, { type: 'image/jpeg' });
            stopLiveCamera();
            handleFileSelect(capturedFile, 'Live Camera Photo');
        }, 'image/jpeg', 0.95);
    }

    function flipCamera() {
        const nextFacing = (currentFacingMode === 'environment') ? 'user' : 'environment';
        openLiveCamera(nextFacing);
    }

    if (closeCameraBtn) closeCameraBtn.addEventListener('click', stopLiveCamera);
    if (cancelCameraBtn) cancelCameraBtn.addEventListener('click', stopLiveCamera);
    if (shutterBtn) shutterBtn.addEventListener('click', capturePhoto);
    if (retakePhotoBtn) retakePhotoBtn.addEventListener('click', retakePhoto);
    if (usePhotoBtn) usePhotoBtn.addEventListener('click', useCapturedPhoto);
    if (flipCameraBtn) flipCameraBtn.addEventListener('click', flipCamera);

    if (cameraModal) {
        cameraModal.addEventListener('click', (e) => {
            if (e.target === cameraModal) stopLiveCamera();
        });
    }

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && cameraModal && cameraModal.style.display === 'flex') {
            stopLiveCamera();
        }
    });

    // Drag & Drop handlers
    if (uploadArea) {
        ['dragenter', 'dragover'].forEach(eventName => {
            uploadArea.addEventListener(eventName, (e) => {
                e.preventDefault();
                uploadArea.classList.add('drag-over');
            });
        });

        ['dragleave', 'drop'].forEach(eventName => {
            uploadArea.addEventListener(eventName, (e) => {
                e.preventDefault();
                uploadArea.classList.remove('drag-over');
            });
        });

        uploadArea.addEventListener('drop', (e) => {
            const files = e.dataTransfer.files;
            if (files && files.length > 0) {
                handleFileSelect(files[0], 'Dropped Image');
            }
        });
    }

    if (imageInput) {
        imageInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length > 0) {
                handleFileSelect(e.target.files[0], 'Device File: ' + e.target.files[0].name);
            }
        });
    }

    if (cameraInput) {
        cameraInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length > 0) {
                handleFileSelect(e.target.files[0], 'Camera Photo: ' + e.target.files[0].name);
            }
        });
    }

    function handleFileSelect(file, sourceLabel = null) {
        if (!file || !file.type.match('image.*')) {
            alert('Please select a valid image file (JPG, JPEG, PNG, WEBP).');
            return;
        }

        selectedFile = file;

        if (previewSourceTag) {
            previewSourceTag.textContent = sourceLabel || ('File: ' + (file.name || 'skin_image.jpg'));
            if (sourceLabel && sourceLabel.includes('Live Camera')) {
                previewSourceTag.style.background = '#ecfdf5';
                previewSourceTag.style.borderColor = '#a7f3d0';
                previewSourceTag.style.color = '#047857';
            } else {
                previewSourceTag.style.background = '#eff6ff';
                previewSourceTag.style.borderColor = '#bfdbfe';
                previewSourceTag.style.color = '#1d4ed8';
            }
        }

        if (previewFileInfo && file.size) {
            previewFileInfo.textContent = `${(file.size / 1024).toFixed(1)} KB`;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            if (imagePreview) imagePreview.src = e.target.result;
            if (uploadArea) uploadArea.style.display = 'none';
            if (previewContainer) previewContainer.classList.add('active');
        };
        reader.readAsDataURL(file);
    }

    if (removeImageBtn) {
        removeImageBtn.addEventListener('click', () => {
            selectedFile = null;
            if (imageInput) imageInput.value = '';
            if (cameraInput) cameraInput.value = '';
            if (imagePreview) imagePreview.src = '';
            if (previewContainer) previewContainer.classList.remove('active');
            if (uploadArea) uploadArea.style.display = 'flex';
            if (resultsSection) resultsSection.classList.remove('active');
        });
    }

    if (changeImageBtn) {
        changeImageBtn.addEventListener('click', () => {
            if (previewContainer) previewContainer.classList.remove('active');
            if (uploadArea) uploadArea.style.display = 'flex';
        });
    }

    // Primary Screening Submit
    if (analyzeBtn) {
        analyzeBtn.addEventListener('click', async () => {
            const fileToUpload = selectedFile || (imageInput && imageInput.files[0]) || (cameraInput && cameraInput.files[0]);

            if (!fileToUpload) {
                alert('Please upload a skin image before running analysis.');
                return;
            }

            const checkedSymptoms = Array.from(document.querySelectorAll('.symptoms-grid input[type="checkbox"]:checked'))
                .map(cb => cb.value);

            const formData = new FormData();
            formData.append('image', fileToUpload);
            checkedSymptoms.forEach(sym => formData.append('symptoms', sym));

            if (durationInput && durationInput.value) formData.append('duration', durationInput.value);
            if (bodyAreaInput && bodyAreaInput.value) formData.append('body_area', bodyAreaInput.value);
            if (descriptionInput && descriptionInput.value.trim()) formData.append('description', descriptionInput.value.trim());

            const selectedModel = (modelSelect && modelSelect.value) ? modelSelect.value : 'ham10000';
            formData.append('model_type', selectedModel);

            const originalBtnHTML = analyzeBtn.innerHTML;
            analyzeBtn.innerHTML = `<span>Analyzing Skin Image &amp; Symptoms...</span><span class="spinner">...</span>`;
            analyzeBtn.disabled = true;

            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    body: formData
                });
                const resData = await response.json();

                if (!response.ok || resData.status !== 'success') {
                    throw new Error(resData.error || 'Server error occurred during prediction.');
                }

                renderResults(resData.data);
                loadHistory();
            } catch (error) {
                console.error("Prediction Error:", error);
                alert(`Analysis Error: ${error.message}`);
            } finally {
                analyzeBtn.innerHTML = originalBtnHTML;
                analyzeBtn.disabled = false;
            }
        });
    }

    // Follow-up Re-Evaluation Submit
    if (submitFollowupBtn) {
        submitFollowupBtn.addEventListener('click', async () => {
            if (!lastScreeningId) return;

            const answers = {};
            const selects = document.querySelectorAll('.followup-select');
            selects.forEach(sel => {
                const field = sel.dataset.field;
                const val = sel.value;
                if (!val || val === 'None of these') return;
                if (field === 'extra_symptoms') {
                    answers.extra_symptoms = answers.extra_symptoms || [];
                    answers.extra_symptoms.push(val);
                } else if (field === 'evolution') {
                    if (val.toLowerCase().startsWith('yes')) answers.evolution = 'yes';
                } else if (field === 'notes') {
                    answers.notes = answers.notes ? `${answers.notes}; ${val}` : val;
                } else {
                    answers[field] = val;
                }
            });

            if (Object.keys(answers).length === 0) {
                alert('Please select at least one follow-up answer before updating.');
                return;
            }

            const origText = submitFollowupBtn.textContent;
            submitFollowupBtn.textContent = 'Updating Screening...';
            submitFollowupBtn.disabled = true;

            try {
                const response = await fetch('/api/followup', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        screening_id: lastScreeningId,
                        followup_answers: answers
                    })
                });
                const resData = await response.json();
                if (!response.ok || resData.status !== 'success') {
                    throw new Error(resData.error || 'Could not update screening with follow-up answers.');
                }
                renderResults(resData.data);
                loadHistory();
            } catch (error) {
                alert(`Follow-up Error: ${error.message}`);
            } finally {
                submitFollowupBtn.textContent = origText;
                submitFollowupBtn.disabled = false;
            }
        });
    }

    function renderResults(data) {
        const pred = data.prediction;
        const rel = data.reliability;
        const exp = data.explainability;
        const reuploadRequired = Boolean(data.reupload_required);

        const resultsGrid = document.getElementById('resultsGrid');
        const riskCard = document.getElementById('riskCard');
        const top3Card = document.getElementById('top3Card');
        const gradcamCard = document.getElementById('gradcamCard');
        const questionsCard = document.getElementById('questionsCard');
        const qaCard = document.getElementById('qaCard');

        [resultsGrid, riskCard, top3Card, gradcamCard, questionsCard, qaCard].forEach(el => {
            if (el) {
                el.style.display = reuploadRequired ? 'none' : '';
            }
        });

        if (data.screening_id) {
            lastScreeningId = data.screening_id;
        }
        if (pred && pred.disease) {
            lastPredictedDisease = pred.disease;
        }
        if (qaResponseBox) {
            qaResponseBox.style.display = 'none';
            qaResponseBox.innerHTML = '';
        }
        if (qaInput) {
            qaInput.value = '';
        }

        if (activeModelBadge) {
            activeModelBadge.textContent = reuploadRequired
                ? 'Image Quality Check Failed'
                : 'HAM10000 ResNet18 (7 Classes)';
        }

        if (predictionDisease && pred) {
            const diseaseKey = pred.disease;
            const fullDiseaseName = DISEASE_NAMES[diseaseKey] || DISEASE_NAMES[diseaseKey.toLowerCase()] || DISEASE_NAMES[diseaseKey.toUpperCase()] || diseaseKey;
            const categoryInfo = DISEASE_CATEGORIES[diseaseKey] || DISEASE_CATEGORIES[diseaseKey.toLowerCase()] || DISEASE_CATEGORIES[diseaseKey.toUpperCase()];
            const badgeHTML = categoryInfo ? `<span class="badge-tag ${categoryInfo.badgeClass}">${categoryInfo.name}</span>` : '';
            predictionDisease.innerHTML = `${escapeHtml(fullDiseaseName)} ${badgeHTML}`;
        }

        if (predictionConfidence && pred) {
            predictionConfidence.textContent = `Confidence Score: ${Number(pred.confidence).toFixed(2)}%`;
        }

        if (multimodalAlignmentEl && pred) {
            const alignText = pred.multimodal_alignment || 'Aligned';
            multimodalAlignmentEl.textContent = `Multimodal Alignment: ${alignText}`;
        }

        if (uncertaintyLevel && rel) {
            uncertaintyLevel.textContent = `${rel.uncertainty_level} Uncertainty`;
            if (rel.uncertainty_level === 'Low') {
                uncertaintyLevel.style.color = 'var(--success)';
            } else if (rel.uncertainty_level === 'Moderate') {
                uncertaintyLevel.style.color = 'var(--warning)';
            } else {
                uncertaintyLevel.style.color = 'var(--danger)';
            }
        }

        if (reliabilityAdvisory && rel) {
            const marginText = (rel.top2_margin !== undefined && rel.top2_margin !== null) ? ` (Top-2 margin: ${rel.top2_margin}%)` : '';
            reliabilityAdvisory.textContent = `${rel.advisory}${marginText}`;
        }

        // Plain-language Explanation Summary
        if (explanationSummary && exp) {
            explanationSummary.textContent = exp.summary || '';
        }
        if (explanationLimitations && exp) {
            explanationLimitations.textContent = exp.limitations || '';
        }

        // RAG Retrieved Knowledge Passages
        if (ragContainer) {
            const passages = data.rag_knowledge || (exp && exp.rag_passages) || [];
            if (passages.length === 0) {
                ragContainer.innerHTML = '<p class="section-description">No additional reference passages matched this query.</p>';
            } else {
                ragContainer.innerHTML = passages.map(p => `
                    <div class="rag-passage-card">
                        <div class="rag-passage-header">
                            <span class="rag-passage-title">${escapeHtml(p.title)} &mdash; ${escapeHtml(p.section)}</span>
                            <span class="rag-source-badge">${escapeHtml(p.source_file)}</span>
                        </div>
                        <p class="rag-passage-text">${escapeHtml(p.text)}</p>
                    </div>
                `).join('');
            }
        }

        // Top-3 Predictions
        if (top3Container && pred && pred.top3) {
            top3Container.innerHTML = '';
            pred.top3.forEach((item, index) => {
                const diseaseKey = item.class;
                const dName = DISEASE_NAMES[diseaseKey] || DISEASE_NAMES[diseaseKey.toLowerCase()] || DISEASE_NAMES[diseaseKey.toUpperCase()] || diseaseKey;
                const categoryInfo = DISEASE_CATEGORIES[diseaseKey] || DISEASE_CATEGORIES[diseaseKey.toLowerCase()] || DISEASE_CATEGORIES[diseaseKey.toUpperCase()];
                const badgeHTML = categoryInfo ? `<span class="badge-tag ${categoryInfo.badgeClass}" style="margin-left:6px; font-size:10px;">${categoryInfo.name}</span>` : '';

                const card = document.createElement('div');
                card.className = 'prediction-row';
                card.style.cssText = "padding:14px; margin-bottom:12px; border:1px solid #dce4ef; border-radius:12px; background:#f8fafc;";
                card.innerHTML = `
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                        <span style="font-weight:600; display:flex; align-items:center;">
                            ${index + 1}. ${escapeHtml(dName)} ${badgeHTML}
                        </span>
                        <span style="color:var(--accent-light); font-weight:700; font-size:15px;">${Number(item.confidence).toFixed(2)}%</span>
                    </div>
                    <div class="confidence-bar-bg">
                        <div class="confidence-bar-fill" style="width: ${Math.min(100, Math.max(3, item.confidence))}%;"></div>
                    </div>
                `;
                top3Container.appendChild(card);
            });
        }

        // Grad-CAM Image
        if (gradcamImage && exp) {
            if (exp.gradcam_available && exp.gradcam_url) {
                gradcamImage.src = exp.gradcam_url;
                gradcamImage.style.display = 'block';
            } else {
                gradcamImage.style.display = 'none';
            }
        }

        // Image Quality Card
        const qualityContainer = document.getElementById('qualityContainer');
        if (qualityContainer && data.image_quality) {
            const iq = data.image_quality;
            qualityContainer.style.display = 'flex';
            const statusColor = iq.is_acceptable ? 'var(--success)' : 'var(--danger)';
            const statusIcon = iq.is_acceptable ? 'OK' : '!';
            const reuploadNote = iq.reupload_recommended
                ? `<div style="width:100%; color:var(--danger); font-size:13px; margin-top:6px; font-weight:600;">Notice: ${escapeHtml(iq.advisory)}</div>`
                : `<div style="width:100%; color:var(--text-secondary); font-size:13px; margin-top:4px;">${escapeHtml(iq.advisory)}</div>`;

            qualityContainer.innerHTML = `
                <div style="display:flex; align-items:center; gap:10px;">
                    <span style="display:grid; place-items:center; width:30px; height:30px; border-radius:50%; background:${statusColor}22; color:${statusColor}; font-weight:bold; font-size:12px;">${statusIcon}</span>
                    <div>
                        <strong style="color:var(--text-primary); font-size:14px;">Image Quality: ${escapeHtml(iq.sharpness_level || 'Evaluated')} (${iq.quality_score}/100)</strong>
                        <small style="display:block; color:var(--text-secondary);">Lighting: ${escapeHtml(iq.lighting_level || 'Normal')} | Res: ${escapeHtml(iq.metrics?.dimensions || 'Standard')}</small>
                    </div>
                </div>
                <div class="quality-metrics">
                    <span class="quality-pill">Sharpness: <strong>${iq.metrics?.sharpness ?? '—'}</strong></span>
                    <span class="quality-pill">Contrast: <strong>${iq.metrics?.contrast ?? '—'}</strong></span>
                </div>
                ${reuploadNote}
            `;
        }

        // Risk Assessment Card
        const riskContainer = document.getElementById('riskContainer');
        if (riskContainer && data.risk_assessment) {
            const ra = data.risk_assessment;
            const pClass = ra.priority_level === 'High' ? 'risk-priority-high' : (ra.priority_level === 'Moderate' ? 'risk-priority-moderate' : 'risk-priority-low');
            const pBadgeClass = ra.priority_level === 'High' ? 'badge-malignant' : (ra.priority_level === 'Moderate' ? 'badge-precancerous' : 'badge-benign');
            const reasonsHTML = (ra.reasoning || []).map(r => `<li>${escapeHtml(r)}</li>`).join('');

            riskContainer.innerHTML = `
                <div class="risk-priority-banner ${pClass}">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                        <span style="font-size:16px; font-weight:700;">
                            Screening Urgency: <span class="badge-tag ${pBadgeClass}" style="font-size:13px;">${escapeHtml(ra.priority_level)} Priority</span>
                        </span>
                        <span style="font-size:13px; font-weight:600; color:var(--text-secondary);">${escapeHtml(ra.urgency_timeline)}</span>
                    </div>
                    <ul class="reasoning-list">${reasonsHTML}</ul>
                    <div style="margin-top:12px; padding:12px 14px; background:rgba(37, 99, 235, 0.06); border:1px solid #bfdbfe; border-radius:10px; font-size:13.5px;">
                        <strong style="color:var(--accent-light);">Evaluation Guidance:</strong>
                        <p style="margin-top:4px; color:var(--text-primary);">${escapeHtml(ra.recommendation)}</p>
                    </div>
                    <p style="margin-top:10px; font-size:11.5px; color:var(--text-secondary); font-style:italic;">
                        ${escapeHtml(ra.disclaimer)}
                    </p>
                </div>
            `;
        }

        // Adaptive Follow-up Questions
        const questionsContainer = document.getElementById('questionsContainer');
        const questionsSummaryPrompt = document.getElementById('questionsSummaryPrompt');
        if (questionsContainer && data.clinical_questions) {
            const cq = data.clinical_questions;
            if (questionsSummaryPrompt && cq.summary_prompt) {
                questionsSummaryPrompt.textContent = cq.summary_prompt;
            }
            questionsContainer.innerHTML = '';
            const qList = cq.questions || [];
            qList.forEach((q, idx) => {
                const impBadge = q.importance === 'High' ? 'badge-malignant' : 'badge-precancerous';
                const optionsHTML = (q.options || []).length > 0
                    ? `<select class="followup-select" data-field="${escapeHtml(q.field || 'notes')}">
                            <option value="">Select an answer (optional)</option>
                            ${q.options.map(opt => `<option value="${escapeHtml(opt)}">${escapeHtml(opt)}</option>`).join('')}
                       </select>`
                    : '';

                const qDiv = document.createElement('div');
                qDiv.className = 'question-item';
                qDiv.innerHTML = `
                    <div class="question-header">
                        <span style="color:var(--accent-light); font-weight:600;">#${idx + 1} &mdash; ${escapeHtml(q.category)}</span>
                        <span class="badge-tag ${impBadge}" style="font-size:10px;">${escapeHtml(q.importance)} Priority</span>
                    </div>
                    <div class="question-text">${escapeHtml(q.question)}</div>
                    <div class="question-rationale">Clinical purpose: ${escapeHtml(q.rationale)}</div>
                    ${optionsHTML}
                `;
                questionsContainer.appendChild(qDiv);
            });

            if (followupActions) {
                followupActions.style.display = (qList.length > 0 && lastScreeningId) ? 'flex' : 'none';
            }
        }

        if (resultsSection) {
            resultsSection.style.display = 'block';
            resultsSection.classList.add('active');
            resultsSection.scrollIntoView({ behavior: 'smooth' });
        }
    }

    async function loadHistory(isManual = false) {
        if (!historyList) return;
        if (isManual && refreshHistoryBtn) {
            refreshHistoryBtn.disabled = true;
            refreshHistoryBtn.textContent = 'Refreshing...';
        }
        try {
            const response = await fetch(`/api/history?limit=20&_t=${Date.now()}`, {
                cache: 'no-store'
            });
            const resData = await response.json();
            if (!response.ok || resData.status !== 'success') {
                throw new Error(resData.error || 'Failed to load screening history.');
            }

            const records = resData.records || [];
            const storage = resData.storage || {};
            if (historyStorageInfo) {
                const modeLabel = storage.backend === 'mongodb' ? 'MongoDB' : 'Local JSON Store (MongoDB fallback)';
                const totalCount = storage.stored_records ?? records.length;
                const syncedTime = new Date().toLocaleTimeString();
                historyStorageInfo.textContent = `Storage: ${modeLabel} | Showing ${records.length} of ${totalCount} saved records | Updated ${syncedTime}`;
            }

            if (records.length === 0) {
                historyList.innerHTML = '<p class="history-meta">No screening records saved yet.</p>';
            } else {
                historyList.innerHTML = records.map(r => {
                    const label = DISEASE_NAMES[r.predicted_class] || r.predicted_class || 'Unknown';
                    const timeStr = r.timestamp ? new Date(r.timestamp).toLocaleString() : '';
                    const symText = (r.symptoms && r.symptoms.length > 0) ? r.symptoms.join(', ') : 'None';
                    return `
                        <div class="history-item">
                            <div>
                                <strong>${escapeHtml(label)}</strong> (${Number(r.confidence || 0).toFixed(1)}%)
                                <div class="history-meta">
                                    Priority: ${escapeHtml(r.priority_level || 'N/A')} | Uncertainty: ${escapeHtml(r.uncertainty_level || 'N/A')} | Symptoms: ${escapeHtml(symText)}
                                </div>
                            </div>
                            <div class="history-meta">${escapeHtml(timeStr)}</div>
                        </div>
                    `;
                }).join('');
            }

            if (isManual && refreshHistoryBtn) {
                refreshHistoryBtn.textContent = 'Refreshed';
                setTimeout(() => {
                    refreshHistoryBtn.textContent = 'Refresh History';
                    refreshHistoryBtn.disabled = false;
                }, 900);
            }
        } catch (err) {
            if (historyStorageInfo) {
                historyStorageInfo.textContent = 'Screening history unavailable.';
            }
            if (isManual && refreshHistoryBtn) {
                refreshHistoryBtn.textContent = 'Refresh History';
                refreshHistoryBtn.disabled = false;
            }
        }
    }

    if (refreshHistoryBtn) {
        refreshHistoryBtn.addEventListener('click', (e) => {
            e.preventDefault();
            loadHistory(true);
        });
    }

    // Interactive RAG Question-Answer Section
    async function submitRagQuestion() {
        if (!qaInput || !qaResponseBox) return;
        const question = qaInput.value.trim();
        if (!question) {
            alert('Please enter a question about the skin condition.');
            return;
        }

        const origLabel = askRagBtn ? askRagBtn.textContent : 'Ask';
        if (askRagBtn) {
            askRagBtn.textContent = 'Retrieving...';
            askRagBtn.disabled = true;
        }

        try {
            const response = await fetch('/api/ask', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    question,
                    screening_id: lastScreeningId,
                    disease: lastPredictedDisease
                })
            });
            const resData = await response.json();
            if (!response.ok || resData.status !== 'success') {
                throw new Error(resData.error || 'Failed to retrieve an answer.');
            }
            const qa = resData.data;
            const sources = (qa.rag_sources || []).map(s => `<span class="rag-source-badge">${escapeHtml(s)}</span>`).join(' ');
            qaResponseBox.innerHTML = `
                <div class="explanation-summary-box">
                    <p>${escapeHtml(qa.answer)}</p>
                    <div style="margin-top:8px; display:flex; gap:6px; flex-wrap:wrap;">${sources}</div>
                    <p class="explanation-limitations">${escapeHtml(qa.limitations)}</p>
                </div>
            `;
            qaResponseBox.style.display = 'block';
        } catch (err) {
            alert(`Q&A Error: ${err.message}`);
        } finally {
            if (askRagBtn) {
                askRagBtn.textContent = origLabel;
                askRagBtn.disabled = false;
            }
        }
    }

    if (askRagBtn) {
        askRagBtn.addEventListener('click', submitRagQuestion);
    }
    if (qaInput) {
        qaInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                submitRagQuestion();
            }
        });
    }

    loadHistory(false);
});
