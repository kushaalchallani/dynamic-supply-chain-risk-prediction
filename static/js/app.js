/**
 * Supply Chain Risk Prediction System - Frontend JavaScript
 * Handles form interactions, API calls, and dynamic UI updates
 */

// API Configuration
const API_BASE_URL = window.location.origin;
const API_ENDPOINTS = {
    predict: `${API_BASE_URL}/api/predict`,
    validate: `${API_BASE_URL}/api/validate`,
    sampleData: `${API_BASE_URL}/api/sample-data`,
    health: `${API_BASE_URL}/api/health`
};

// Global variables
let currentSampleData = [];
let isFormSubmitting = false;

// DOM Elements
const predictionForm = document.getElementById('predictionForm');
const loadingSpinner = document.getElementById('loadingSpinner');
const resultsSection = document.getElementById('resultsSection');
const resultsContent = document.getElementById('resultsContent');
const loadSampleBtn = document.getElementById('loadSampleBtn');
const predictBtn = document.getElementById('predictBtn');
const sampleModal = document.getElementById('sampleModal');
const closeModal = document.getElementById('closeModal');
const sampleDataList = document.getElementById('sampleDataList');

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
    setupEventListeners();
    checkApiHealth();
});

/**
 * Initialize the application
 */
function initializeApp() {
    console.log('🚀 Supply Chain Risk Prediction System - Initializing...');
    
    // Load sample data
    loadSampleData();
    
    // Setup form validation
    setupFormValidation();
    
    // Setup keyboard shortcuts
    setupKeyboardShortcuts();
    
    console.log('✅ Application initialized successfully');
}

/**
 * Setup event listeners for all interactive elements
 */
function setupEventListeners() {
    // Form submission
    predictionForm.addEventListener('submit', handleFormSubmit);
    
    // Sample data button
    loadSampleBtn.addEventListener('click', openSampleModal);
    
    // Modal controls
    closeModal.addEventListener('click', closeSampleModal);
    sampleModal.addEventListener('click', function(e) {
        if (e.target === sampleModal) {
            closeSampleModal();
        }
    });
    
    // Form reset
    predictionForm.addEventListener('reset', function() {
        setTimeout(() => {
            hideResults();
            resetFormStyles();
        }, 100);
    });
    
    // Real-time validation
    const inputs = predictionForm.querySelectorAll('input, select');
    inputs.forEach(input => {
        input.addEventListener('blur', validateField);
        input.addEventListener('input', clearFieldError);
    });
}

/**
 * Setup keyboard shortcuts
 */
function setupKeyboardShortcuts() {
    document.addEventListener('keydown', function(e) {
        // Ctrl/Cmd + Enter to submit form
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            e.preventDefault();
            if (!isFormSubmitting) {
                predictionForm.dispatchEvent(new Event('submit'));
            }
        }
        
        // Escape to close modal
        if (e.key === 'Escape') {
            closeSampleModal();
        }
    });
}

/**
 * Check API health status
 */
async function checkApiHealth() {
    try {
        const response = await fetch(API_ENDPOINTS.health);
        const data = await response.json();
        
        if (data.status === 'healthy' && data.predictor_ready) {
            console.log('✅ API is healthy and predictor is ready');
            updateSystemStatus(true);
        } else {
            console.warn('⚠️ API is running but predictor may not be ready');
            updateSystemStatus(false);
        }
    } catch (error) {
        console.error('❌ API health check failed:', error);
        updateSystemStatus(false);
    }
}

/**
 * Update system status indicator
 */
function updateSystemStatus(isHealthy) {
    // You can add a status indicator to the UI here
    const statusClass = isHealthy ? 'system-healthy' : 'system-warning';
    document.body.classList.add(statusClass);
}

/**
 * Handle form submission
 */
async function handleFormSubmit(event) {
    event.preventDefault();
    
    if (isFormSubmitting) {
        return;
    }
    
    // Validate form first
    if (!validateForm()) {
        showError('Please fix the validation errors before submitting');
        return;
    }
    
    isFormSubmitting = true;
    
    try {
        // Show loading state
        showLoading();
        hideResults();
        
        // Collect form data
        const formData = collectFormData();
        console.log('📊 Submitting prediction request:', formData);
        
        // Make API request
        const response = await fetch(API_ENDPOINTS.predict, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(formData)
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const result = await response.json();
        console.log('✅ Prediction result:', result);
        
        if (result.success) {
            displayResults(result);
            showSuccess('Risk assessment completed successfully!');
        } else {
            throw new Error(result.error || 'Prediction failed');
        }
        
    } catch (error) {
        console.error('❌ Prediction error:', error);
        showError(`Prediction failed: ${error.message}`);
    } finally {
        hideLoading();
        isFormSubmitting = false;
    }
}

/**
 * Collect form data into object
 */
function collectFormData() {
    const formData = new FormData(predictionForm);
    const data = {};
    
    // Convert FormData to regular object with proper types
    for (let [key, value] of formData.entries()) {
        // Convert numeric fields to numbers
        if ([
            'financial_health_score', 'delivery_performance', 'quality_score',
            'price_volatility', 'geopolitical_risk', 'weather_impact_score',
            'lead_time_days', 'inventory_turnover'
        ].includes(key)) {
            data[key] = parseFloat(value);
        } else {
            data[key] = value;
        }
    }
    
    return data;
}

/**
 * Display prediction results
 */
function displayResults(result) {
    const riskLevel = result.risk_category.toLowerCase();
    
    const resultsHTML = `
        <div class="risk-result-card risk-${riskLevel}">
            <div class="risk-header">
                <h3>
                    <i class="fas fa-building"></i>
                    ${result.supplier_name}
                </h3>
                <span class="risk-badge ${riskLevel}">${result.risk_category} Risk</span>
            </div>
            
            <div class="supplier-info">
                <p><strong>Supplier ID:</strong> ${result.supplier_id}</p>
                <p><strong>Prediction Generated:</strong> ${new Date().toLocaleString()}</p>
            </div>
            
            <div class="risk-score ${riskLevel}">
                ${result.risk_score}/100
            </div>
            
            <div class="risk-details">
                ${result.key_risk_factors && result.key_risk_factors.length > 0 ? `
                    <div class="risk-factors">
                        <h4><i class="fas fa-exclamation-triangle"></i> Key Risk Factors</h4>
                        <ul>
                            ${result.key_risk_factors.map(factor => `<li>${factor}</li>`).join('')}
                        </ul>
                    </div>
                ` : ''}
                
                ${result.recommendations && result.recommendations.length > 0 ? `
                    <div class="risk-recommendations">
                        <h4><i class="fas fa-lightbulb"></i> Recommendations</h4>
                        <ul>
                            ${result.recommendations.map(rec => `<li>${rec}</li>`).join('')}
                        </ul>
                    </div>
                ` : ''}
            </div>
            
            <div class="model-info" style="margin-top: 1.5rem; padding-top: 1.5rem; border-top: 1px solid #e5e7eb; font-size: 0.875rem; color: #6b7280;">
                <p><i class="fas fa-brain"></i> <strong>Model:</strong> ${result.model_info.algorithm} (${result.model_info.accuracy})</p>
            </div>
        </div>
    `;
    
    resultsContent.innerHTML = resultsHTML;
    showResults();
    
    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

/**
 * Load sample data from API
 */
async function loadSampleData() {
    try {
        const response = await fetch(API_ENDPOINTS.sampleData);
        const data = await response.json();
        
        if (data.success) {
            currentSampleData = data.samples;
            console.log('✅ Sample data loaded:', currentSampleData.length, 'samples');
        } else {
            console.warn('⚠️ Failed to load sample data');
        }
    } catch (error) {
        console.error('❌ Error loading sample data:', error);
    }
}

/**
 * Open sample data modal
 */
function openSampleModal() {
    if (currentSampleData.length === 0) {
        showError('Sample data is not available');
        return;
    }
    
    const sampleHTML = currentSampleData.map((sample, index) => `
        <div class="sample-item" onclick="loadSampleIntoForm(${index})">
            <h4>${sample.supplier_name}</h4>
            <p><strong>ID:</strong> ${sample.supplier_id} | <strong>Country:</strong> ${sample.country} | <strong>Tier:</strong> ${sample.supplier_tier}</p>
            <p><strong>Financial Health:</strong> ${sample.financial_health_score} | <strong>Delivery:</strong> ${sample.delivery_performance}%</p>
        </div>
    `).join('');
    
    sampleDataList.innerHTML = sampleHTML;
    sampleModal.style.display = 'block';
}

/**
 * Close sample data modal
 */
function closeSampleModal() {
    sampleModal.style.display = 'none';
}

/**
 * Load sample data into form
 */
function loadSampleIntoForm(index) {
    const sample = currentSampleData[index];
    
    if (!sample) {
        showError('Sample data not found');
        return;
    }
    
    // Fill form fields
    Object.keys(sample).forEach(key => {
        const input = document.getElementById(key) || document.querySelector(`[name="${key}"]`);
        if (input) {
            input.value = sample[key];
            // Trigger change event for validation
            input.dispatchEvent(new Event('change'));
        }
    });
    
    closeSampleModal();
    showSuccess(`Loaded sample data for ${sample.supplier_name}`);
    
    // Clear any previous results
    hideResults();
}

/**
 * Form validation functions
 */
function setupFormValidation() {
    // Add validation styles
    const style = document.createElement('style');
    style.textContent = `
        .form-group.error input,
        .form-group.error select {
            border-color: var(--danger-color);
            background-color: rgba(239, 68, 68, 0.05);
        }
        
        .form-group.success input,
        .form-group.success select {
            border-color: var(--success-color);
        }
        
        .error-message {
            color: var(--danger-color);
            font-size: var(--font-size-xs);
            margin-top: var(--spacing-1);
        }
    `;
    document.head.appendChild(style);
}

function validateForm() {
    let isValid = true;
    const inputs = predictionForm.querySelectorAll('input[required], select[required]');
    
    inputs.forEach(input => {
        if (!validateField({ target: input })) {
            isValid = false;
        }
    });
    
    return isValid;
}

function validateField(event) {
    const input = event.target;
    const formGroup = input.closest('.form-group');
    const value = input.value.trim();
    
    // Clear previous state
    clearFieldError({ target: input });
    
    // Required field validation
    if (input.required && !value) {
        setFieldError(formGroup, 'This field is required');
        return false;
    }
    
    // Number range validation
    if (input.type === 'number' && value) {
        const num = parseFloat(value);
        const min = parseFloat(input.min);
        const max = parseFloat(input.max);
        
        if (min !== undefined && num < min) {
            setFieldError(formGroup, `Value must be at least ${min}`);
            return false;
        }
        
        if (max !== undefined && num > max) {
            setFieldError(formGroup, `Value must not exceed ${max}`);
            return false;
        }
    }
    
    // Success state
    if (value) {
        formGroup.classList.add('success');
    }
    
    return true;
}

function setFieldError(formGroup, message) {
    formGroup.classList.add('error');
    formGroup.classList.remove('success');
    
    // Remove existing error message
    const existingError = formGroup.querySelector('.error-message');
    if (existingError) {
        existingError.remove();
    }
    
    // Add new error message
    const errorDiv = document.createElement('div');
    errorDiv.className = 'error-message';
    errorDiv.textContent = message;
    formGroup.appendChild(errorDiv);
}

function clearFieldError(event) {
    const input = event.target;
    const formGroup = input.closest('.form-group');
    
    formGroup.classList.remove('error');
    
    const errorMessage = formGroup.querySelector('.error-message');
    if (errorMessage) {
        errorMessage.remove();
    }
    
    // Add success state for non-empty valid fields
    if (input.value.trim()) {
        formGroup.classList.add('success');
    } else {
        formGroup.classList.remove('success');
    }
}

function resetFormStyles() {
    const formGroups = predictionForm.querySelectorAll('.form-group');
    formGroups.forEach(group => {
        group.classList.remove('error', 'success');
        const errorMessage = group.querySelector('.error-message');
        if (errorMessage) {
            errorMessage.remove();
        }
    });
}

/**
 * UI state management functions
 */
function showLoading() {
    loadingSpinner.style.display = 'block';
    predictBtn.disabled = true;
    predictBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';
}

function hideLoading() {
    loadingSpinner.style.display = 'none';
    predictBtn.disabled = false;
    predictBtn.innerHTML = '<i class="fas fa-brain"></i> Predict Risk Score';
}

function showResults() {
    resultsSection.style.display = 'block';
}

function hideResults() {
    resultsSection.style.display = 'none';
}

/**
 * Notification functions
 */
function showSuccess(message) {
    showNotification(message, 'success');
}

function showError(message) {
    showNotification(message, 'error');
}

function showNotification(message, type = 'info') {
    // Create notification element
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.innerHTML = `
        <i class="fas fa-${type === 'success' ? 'check-circle' : type === 'error' ? 'exclamation-circle' : 'info-circle'}"></i>
        <span>${message}</span>
        <button class="notification-close">&times;</button>
    `;
    
    // Add styles if not already added
    if (!document.querySelector('#notification-styles')) {
        const style = document.createElement('style');
        style.id = 'notification-styles';
        style.textContent = `
            .notification {
                position: fixed;
                top: 20px;
                right: 20px;
                background: white;
                padding: 1rem 1.5rem;
                border-radius: 0.75rem;
                box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
                border-left: 4px solid var(--primary-color);
                z-index: 1000;
                display: flex;
                align-items: center;
                gap: 0.75rem;
                max-width: 400px;
                animation: slideInRight 0.3s ease-out;
            }
            
            .notification-success {
                border-left-color: var(--success-color);
                color: var(--success-color);
            }
            
            .notification-error {
                border-left-color: var(--danger-color);
                color: var(--danger-color);
            }
            
            .notification-close {
                background: none;
                border: none;
                font-size: 1.25rem;
                cursor: pointer;
                color: var(--gray-400);
                margin-left: auto;
            }
            
            .notification-close:hover {
                color: var(--gray-600);
            }
            
            @keyframes slideInRight {
                from {
                    opacity: 0;
                    transform: translateX(100%);
                }
                to {
                    opacity: 1;
                    transform: translateX(0);
                }
            }
            
            @keyframes slideOutRight {
                from {
                    opacity: 1;
                    transform: translateX(0);
                }
                to {
                    opacity: 0;
                    transform: translateX(100%);
                }
            }
        `;
        document.head.appendChild(style);
    }
    
    // Add to DOM
    document.body.appendChild(notification);
    
    // Close button handler
    const closeBtn = notification.querySelector('.notification-close');
    closeBtn.addEventListener('click', () => removeNotification(notification));
    
    // Auto-remove after 5 seconds
    setTimeout(() => {
        if (notification.parentNode) {
            removeNotification(notification);
        }
    }, 5000);
}

function removeNotification(notification) {
    notification.style.animation = 'slideOutRight 0.3s ease-out';
    setTimeout(() => {
        if (notification.parentNode) {
            notification.parentNode.removeChild(notification);
        }
    }, 300);
}

/**
 * Utility functions
 */
function formatNumber(num, decimals = 2) {
    return Number(num).toFixed(decimals);
}

function capitalizeFirst(str) {
    return str.charAt(0).toUpperCase() + str.slice(1);
}

// Export for testing
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        collectFormData,
        validateForm,
        formatNumber,
        capitalizeFirst
    };
}