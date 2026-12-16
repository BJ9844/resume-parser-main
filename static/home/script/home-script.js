document.addEventListener("DOMContentLoaded", function () {

    const fileInput = document.getElementById('fileInput');
    const dropZone = document.getElementById('dropZone');
    const fileName = document.getElementById('fileName');
    const submitBtn = document.getElementById('submitBtn');
    const pdfIframe = document.getElementById('pdfIframe');
    const pdfOpenLink = document.getElementById('pdfOpenLink');
    const skillsChips = document.getElementById('skillsChips');
    const experienceChips = document.getElementById('experienceChips');
    const educationChips = document.getElementById('educationChips');
    const updatePredictionBtn = document.getElementById('updatePredictionBtn');
    const initialStateElement = document.getElementById('initialResumeState');
    const modelSelect = document.getElementById('modelSelect');
    const modelAbout = document.getElementById('modelAbout');
    const leftCol = document.getElementById('leftCol');
    const pdfPanel = document.getElementById('pdfPanel');
    const pdfToggle = document.getElementById('pdfToggle');
    const pdfToggleHint = document.getElementById('pdfToggleHint');
    const jobTitlePanel = document.getElementById('jobTitlePanel');
    const genPanel = document.getElementById('genPanel');

    // Marks where the top-3 and generative-reading panels live in the right column, so they can go back.
    const jobTitleHome = document.createComment('job-title-panel home');
    jobTitlePanel.parentNode.insertBefore(jobTitleHome, jobTitlePanel);

    // Collapsed: the preview shrinks to its title bar and the top-3 and
    // generative-reading panels move into the freed space under it. Expanded: both go back.
    function setPreviewCollapsed(collapsed) {
        pdfPanel.classList.toggle('is-collapsed', collapsed);
        pdfToggle.setAttribute('aria-expanded', String(!collapsed));
        pdfToggleHint.textContent = collapsed ? 'Show ▾' : 'Hide ▴';
        if (collapsed) {
            leftCol.appendChild(jobTitlePanel);
            leftCol.appendChild(genPanel);
        } else {
            jobTitleHome.parentNode.insertBefore(jobTitlePanel, jobTitleHome.nextSibling);
            jobTitlePanel.parentNode.insertBefore(genPanel, jobTitlePanel.nextSibling);
        }
    }

    pdfToggle.addEventListener('click', function() {
        setPreviewCollapsed(!pdfPanel.classList.contains('is-collapsed'));
    });

    // One row of elements per predicted job (rank 1, 2, and 3).
    const predictionRows = [
        {
            valueEl: document.getElementById('predictedJobValue1'),
            badgeEl: document.getElementById('confidenceBadge1'),
        },
        {
            valueEl: document.getElementById('predictedJobValue2'),
            badgeEl: document.getElementById('confidenceBadge2'),
        },
        {
            valueEl: document.getElementById('predictedJobValue3'),
            badgeEl: document.getElementById('confidenceBadge3'),
        },
    ];

    // Keeps track of which resume we're currently working with, and which
    // of its skills are currently toggled "on". Both get set after a
    // successful upload (or when the page loads with a previous resume
    // already in the session).
    let currentResumeId = null;
    let selectedSkills = new Set();

    // "How AI reads you" state: every trained model, which one the person
    // is currently looking through, and the latest reading by ALL models.
    let availableModels = [];
    let selectedModel = null;
    let currentComparison = [];

    modelSelect.addEventListener('change', function() {
        selectedModel = modelSelect.value;
        renderModelAbout();
        renderReading();
    });

    hydrateFromInitialState();

    fileInput.addEventListener('change', function(e) {
        var file = e.target.files[0];
        if (file) processFile(file);
    });

    dropZone.addEventListener('dragover', function(e) {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', function() {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', function(e) {
        e.preventDefault();
        dropZone.classList.remove('dragover');

        var file = e.dataTransfer.files[0];

        if (file && file.type === 'application/pdf') {
            fileInput.files = e.dataTransfer.files;
            processFile(file);
        }
    });

    function processFile(file) {
        fileName.textContent = file.name;
        submitBtn.disabled = false;
        var url = URL.createObjectURL(file);
        pdfIframe.src = url;
        if (pdfOpenLink) {
            pdfOpenLink.href = url;
        }
    }

    submitBtn.addEventListener('click', function() {
        submitBtn.textContent = 'Submitting...';
        submitBtn.disabled = true;

        var formData = new FormData();
        formData.append('resume', fileInput.files[0]);
        if (selectedModel) formData.append('model', selectedModel);
        
        const csrfToken = document.querySelector('[name=csrfmiddlewaretoken]').value;
        formData.append('csrfmiddlewaretoken', csrfToken);

        fetch('/upload-resume/', {
            method: 'POST',
            body: formData
        })
        .then(function(response) {
            return response.text().then(function(bodyText) {
                let data = {};
                try {
                    data = bodyText ? JSON.parse(bodyText) : {};
                } catch (parseError) {
                    data = {};
                }

                if (!response.ok) {
                    const serverMessage = data.error || ('Upload failed with status ' + response.status);
                    throw new Error(serverMessage);
                }
                return data;
            });
        })
        .then(function(data) {
            if (data.error) {
                throw new Error(data.error);
            }

            const extractedData = data.extracted_data || data.extractedData || {};
            const topPredictions = getTopPredictionsFromResponse(data);
            const resumeUrl = data.url || data.resume_url || '';

            currentResumeId = data.resume_id || null;

            updateExtractedPanel(extractedData);
            currentComparison = Array.isArray(data.comparison) ? data.comparison : [];
            if (currentComparison.length) {
                renderReading();
            } else {
                updateTopPredictionsPanel(topPredictions);
            }
            if (resumeUrl) {
                pdfIframe.src = resumeUrl;
                if (pdfOpenLink) {
                    pdfOpenLink.href = resumeUrl;
                }
                fileName.textContent = extractFilename(resumeUrl);
            }
            setPreviewCollapsed(true);
            setGenerativeReady(Boolean(currentResumeId));
            genOutput.innerHTML = '';
            addLine(genOutput, 'span', 'Ready: ask a generative model to read this resume.', 'muted');
            submitBtn.textContent = 'Done ✓';
            submitBtn.disabled = false;
        })
        .catch(function(error) {
            submitBtn.textContent = error.message || 'Error — try again';
            submitBtn.disabled = false;
        });

    }); 

    updatePredictionBtn.addEventListener('click', function() {
        if (!currentResumeId) {
            return;
        }

        const skillsToSend = Array.from(selectedSkills);
        if (skillsToSend.length === 0) {
            updatePredictionBtn.textContent = 'Select at least 1 skill';
            setTimeout(function() {
                updatePredictionBtn.textContent = 'Re-read with these skills';
            }, 1500);
            return;
        }

        updatePredictionBtn.textContent = 'Updating...';
        updatePredictionBtn.disabled = true;

        const csrfToken = document.querySelector('[name=csrfmiddlewaretoken]').value;

        fetch('/upload-resume/update-prediction/', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'X-CSRFToken': csrfToken,
            },
            body: JSON.stringify({
                resume_id: currentResumeId,
                selected_skills: skillsToSend,
                model: selectedModel,
            }),
        })
        .then(function(response) {
            return response.text().then(function(bodyText) {
                let data = {};
                try {
                    data = bodyText ? JSON.parse(bodyText) : {};
                } catch (parseError) {
                    data = {};
                }

                if (!response.ok) {
                    const serverMessage = data.error || ('Update failed with status ' + response.status);
                    throw new Error(serverMessage);
                }
                return data;
            });
        })
        .then(function(data) {
            if (data.error) {
                throw new Error(data.error);
            }

            currentComparison = Array.isArray(data.comparison) ? data.comparison : [];
            if (currentComparison.length) {
                renderReading();
            } else {
                updateTopPredictionsPanel(getTopPredictionsFromResponse(data));
            }

            updatePredictionBtn.textContent = 'Re-read ✓';
            updatePredictionBtn.disabled = false;
        })
        .catch(function(error) {
            updatePredictionBtn.textContent = error.message || 'Error — try again';
            updatePredictionBtn.disabled = false;
        });
    });

    function updateExtractedPanel(extractedData) {
        const experience = extractedData.experience || [];
        const education = extractedData.education || [];
        const skills = extractedData.skills || [];

        const experienceLabels = experience
            .map(function(item) { return item.job_title; })
            .filter(Boolean);

        const educationLabels = education
            .map(function(item) { return item.degree; })
            .filter(Boolean);

        renderSkillChips(skills);
        renderChipList(experienceChips, experienceLabels, 'Not detected');
        renderChipList(educationChips, educationLabels, 'Not detected');
    }

    // Renders the skills as clickable chips. Nothing is selected by
    // default -- clicking a chip HIGHLIGHTS it, adding it to the set of
    // skills that will be sent the next time "Update Prediction" is
    // clicked. Only highlighted skills get used.
    function renderSkillChips(skills) {
        skillsChips.innerHTML = '';
        selectedSkills = new Set();
        updatePredictionBtn.disabled = true;

        if (!skills.length) {
            const chip = document.createElement('span');
            chip.className = 'chip';
            chip.textContent = 'Not detected';
            skillsChips.appendChild(chip);
            return;
        }

        skills.forEach(function(skill) {
            const chip = document.createElement('span');
            chip.className = 'chip skill-chip';
            chip.textContent = skill;

            chip.addEventListener('click', function() {
                if (selectedSkills.has(skill)) {
                    selectedSkills.delete(skill);
                    chip.classList.remove('chip-highlighted');
                } else {
                    selectedSkills.add(skill);
                    chip.classList.add('chip-highlighted');
                }
                updatePredictionBtn.disabled = !currentResumeId || selectedSkills.size === 0;
            });

            skillsChips.appendChild(chip);
        });

        updatePredictionBtn.textContent = 'Re-read with these skills';
    }

    // Pull a list of predictions out of the server response. Backend
    // responses include "top_predictions" (a list of up to 3). Older
    // responses (or the initial page-load state) might only have a single
    // "prediction" object, so we wrap that in a list as a fallback.
    function getTopPredictionsFromResponse(data) {
        if (Array.isArray(data.top_predictions) && data.top_predictions.length > 0) {
            return data.top_predictions;
        }
        if (data.prediction) {
            return [data.prediction];
        }
        return [];
    }

    function updateTopPredictionsPanel(topPredictions) {
        for (let i = 0; i < predictionRows.length; i++) {
            const row = predictionRows[i];
            const prediction = topPredictions[i];

            if (!prediction) {
                row.valueEl.textContent = '—';
                row.badgeEl.textContent = '—';
                continue;
            }

            const jobCategory = prediction.job_category || 'Not Trained';
            // Prefer display_confidence (temperature-scaled so the top
            // few candidates are spread out and comparable to each
            // other) since raw confidence can make #2 and #3 round down
            // to 0% when #1 is an overwhelming match.
            const hasDisplay = typeof prediction.display_confidence === 'number';
            const confidence = Number(hasDisplay ? prediction.display_confidence : (prediction.confidence || 0));
            const boundedConfidence = Math.min(Math.max(confidence, 0), 1);
            const confidencePercent = Math.round(boundedConfidence * 100);

            row.valueEl.textContent = jobCategory;
            row.badgeEl.textContent = confidencePercent + '%';
            row.badgeEl.title = hasDisplay && prediction.display_confidence !== prediction.confidence
                ? 'Softened for readability. Raw model probability: ' + Math.round((prediction.confidence || 0) * 100) + '%'
                : 'Model probability for this job title';
        }
    }

    function hydrateFromInitialState() {
        if (!initialStateElement) return;
        try {
            const state = JSON.parse(initialStateElement.textContent || '{}');

            currentResumeId = state.resume_id || null;
            availableModels = Array.isArray(state.models) ? state.models : [];
            selectedModel = state.selected_model || state.default_model || (availableModels[0] && availableModels[0].key) || null;
            populateModelSelect();
            currentComparison = Array.isArray(state.comparison) ? state.comparison : [];

            if (hasExtractedContent(state.extracted_data)) {
                updateExtractedPanel(state.extracted_data);
            }

            const topPredictions = Array.isArray(state.top_predictions) && state.top_predictions.length > 0
                ? state.top_predictions
                : (hasPredictionContent(state.prediction) ? [state.prediction] : []);

            if (currentComparison.length > 0) {
                renderReading();
            } else if (topPredictions.length > 0) {
                updateTopPredictionsPanel(topPredictions);
            }
            if (currentComparison.length > 0 || topPredictions.length > 0) {
                setPreviewCollapsed(true);
            }

            if (state.resume_url) {
                pdfIframe.src = state.resume_url;
                if (pdfOpenLink) {
                    pdfOpenLink.href = state.resume_url;
                }
                fileName.textContent = extractFilename(state.resume_url);
            }
        } catch (error) {
            console.error('Failed to hydrate initial resume state', error);
        }
    }

    function hasExtractedContent(extractedData) {
        if (!extractedData || typeof extractedData !== 'object') return false;
        const skills = extractedData.skills || [];
        const experience = extractedData.experience || [];
        const education = extractedData.education || [];
        return skills.length > 0 || experience.length > 0 || education.length > 0;
    }

    function hasPredictionContent(prediction) {
        if (!prediction || typeof prediction !== 'object') return false;
        const category = String(prediction.job_category || '').trim();
        const confidence = Number(prediction.confidence);
        return Boolean(category) || Number.isFinite(confidence) && confidence > 0;
    }

    function extractFilename(pathValue) {
        if (!pathValue) return 'No file selected';
        const lastSegment = pathValue.split('/').pop();
        return lastSegment || 'No file selected';
    }

    function renderChipList(container, items, emptyLabel) {
        container.innerHTML = '';

        if (!items.length) {
            const chip = document.createElement('span');
            chip.className = 'chip';
            chip.textContent = emptyLabel;
            container.appendChild(chip);
            return;
        }

        items.forEach(function(item) {
            const chip = document.createElement('span');
            chip.className = 'chip';
            chip.textContent = item;
            container.appendChild(chip);
        });
    }


    // ------------------------------------------------------------------
    // "How AI reads you": model picker and the chosen model's reading
    // ------------------------------------------------------------------

    function populateModelSelect() {
        modelSelect.innerHTML = '';
        if (!availableModels.length) {
            const opt = document.createElement('option');
            opt.textContent = 'No trained models';
            opt.value = '';
            modelSelect.appendChild(opt);
            modelSelect.disabled = true;
            modelAbout.textContent = 'Train the models first: python -m resume.ml.train_model';
            return;
        }
        availableModels.forEach(function(m) {
            const opt = document.createElement('option');
            opt.value = m.key;
            opt.textContent = m.name;
            if (m.key === selectedModel) opt.selected = true;
            modelSelect.appendChild(opt);
        });
        if (!availableModels.some(function(m) { return m.key === selectedModel; })) {
            selectedModel = availableModels[0].key;
            modelSelect.value = selectedModel;
        }
        renderModelAbout();
    }

    function renderModelAbout() {
        const meta = availableModels.find(function(m) { return m.key === selectedModel; });
        if (!meta) { modelAbout.textContent = ''; return; }
        let text = meta.about || '';
        if (typeof meta.macro_f1 === 'number') {
            text += ' Test macro-F1: ' + formatPercent(meta.macro_f1) + '.';
        }
        if (meta.key === 'nb_scratch') {
            text += ' Percentages are softened for readability (hover for raw values).';
        }
        modelAbout.textContent = text;
    }

    function chosenReading() {
        if (!currentComparison.length) return null;
        return currentComparison.find(function(c) { return c.model_key === selectedModel; }) || currentComparison[0];
    }

    function renderReading() {
        const chosen = chosenReading();
        if (chosen) {
            updateTopPredictionsPanel(chosen.top_predictions || []);
        }
    }

    function formatPercent(value) {
        const n = Number(value);
        if (!Number.isFinite(n)) return '—';
        return Math.round(Math.min(Math.max(n, 0), 1) * 100) + '%';
    }

    // ------------------------------------------------------------------
    // Generative models: write a title, or explain with quoted evidence
    // ------------------------------------------------------------------

    const genWriteBtn = document.getElementById('genWriteBtn');
    const genExplainBtn = document.getElementById('genExplainBtn');
    const genOutput = document.getElementById('genOutput');

    function setGenerativeReady(ready) {
        genWriteBtn.disabled = !ready;
        genExplainBtn.disabled = !ready;
    }

    // Every piece of model output is added as text, never as HTML.
    function addLine(parent, tag, text, className) {
        const el = document.createElement(tag);
        el.textContent = text;
        if (className) el.className = className;
        parent.appendChild(el);
        return el;
    }

    function renderGenerative(data) {
        genOutput.innerHTML = '';
        if (data.mode === 'write') {
            const list = addLine(genOutput, 'ul', '');
            (data.top || []).forEach(function(t) {
                addLine(list, 'li', t.job_category + ' (' + formatPercent(t.share) + ' of the top 3)');
            });
            addLine(genOutput, 'p', 'Written by FLAN-T5-small, fine-tuned for this project.', 'muted');
            return;
        }
        renderExplanation(data);
    }

    function addSection(title) {
        addLine(genOutput, 'div', title, 'gen-heading');
    }

    function addChips(items, emptyText, className) {
        if (!items.length) {
            addLine(genOutput, 'p', emptyText, 'muted');
            return;
        }
        const box = addLine(genOutput, 'div', '', 'skills-chips');
        items.forEach(function(item) {
            addLine(box, 'span', item, 'chip' + (className ? ' ' + className : ''));
        });
    }

    function renderExplanation(data) {
        const title = data.title || 'none given';
        addSection('Its reading');
        addLine(genOutput, 'p', title, 'gen-title');
        if (!data.valid) {
            addLine(genOutput, 'p', 'This is not one of the job titles it was allowed to choose.', 'muted');
        }
        if (data.why) addLine(genOutput, 'p', 'Its own reason: ' + data.why);

        const evidence = data.evidence || [];
        const found = evidence.filter(function(q) { return q.found; }).map(function(q) { return q.quote; });
        const invented = evidence.filter(function(q) { return !q.found; }).map(function(q) { return q.quote; });
        addSection('Evidence check: ' + found.length + ' of ' + evidence.length + ' quotes are in your resume');
        addChips(found, 'None of what it quoted is in your resume.');
        if (invented.length) {
            addLine(genOutput, 'p', 'Not in your resume (the model made these up):', 'muted');
            addChips(invented, '', 'gen-invented');
        }

        if (data.skill_fit) {
            addSection('Your skills compared with typical ' + title + ' resumes in the training data');
            addLine(genOutput, 'p', 'You have:', 'muted');
            addChips(data.skill_fit.have || [], 'None of the typical skills were detected.');
            addLine(genOutput, 'p', 'Typical, but not detected in yours:', 'muted');
            addChips(data.skill_fit.missing || [], 'Nothing: you have all of them.', 'gen-missing');
        }

        const others = data.second_opinions || [];
        if (others.length) {
            const same = others.filter(function(o) { return o.title === data.title; }).length;
            addSection('Second opinions: ' + same + ' of ' + others.length + ' other readers agree');
            const list = addLine(genOutput, 'ul', '');
            others.forEach(function(o) { addLine(list, 'li', o.name + ': ' + o.title); });
        }

        addLine(genOutput, 'p', 'The title, reason and quotes come from a very small language model and can be wrong. ' +
            'The skill comparison and second opinions are not written by it. Not hiring advice.', 'muted');
    }

    function askGenerative(mode) {
        const askedFor = currentResumeId;
        setGenerativeReady(false);
        genOutput.innerHTML = '';
        addLine(genOutput, 'span', 'Reading… this can take a while the first time.', 'muted');

        fetch('/upload-resume/generate/', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'X-CSRFToken': document.querySelector('[name=csrfmiddlewaretoken]').value,
            },
            body: JSON.stringify({ resume_id: askedFor, mode: mode }),
        })
        .then(function(response) {
            return response.json().then(function(data) {
                if (!response.ok) throw new Error(data.error || ('Failed with status ' + response.status));
                return data;
            });
        })
        .then(function(data) {
            if (askedFor === currentResumeId) renderGenerative(data);
        })
        .catch(function(error) {
            genOutput.innerHTML = '';
            addLine(genOutput, 'span', error.message || 'The model could not be reached.', 'muted');
        })
        .finally(function() {
            setGenerativeReady(Boolean(currentResumeId));
        });
    }

    genWriteBtn.addEventListener('click', function() { askGenerative('write'); });
    genExplainBtn.addEventListener('click', function() { askGenerative('explain'); });
    setGenerativeReady(Boolean(currentResumeId));

});
