// Global chart reference
let performanceChart = null;

// Initialize the dashboard
document.addEventListener('DOMContentLoaded', function() {
    // Initialize the performance chart
    initializePerformanceChart();
    
    // Set up event listeners
    setupEventListeners();
    
    // Load initial data
    updatePerformanceData();
    
    // Set up auto-refresh
    setInterval(updatePerformanceData, 30000); // Update every 30 seconds
});

function initializePerformanceChart() {
    const ctx = document.getElementById('performanceChart').getContext('2d');
    performanceChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Performance Score',
                data: [],
                borderColor: 'rgb(75, 192, 192)',
                tension: 0.1,
                fill: false
            }]
        },
        options: {
            responsive: true,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    title: {
                        display: true,
                        text: 'Performance Score (%)'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Date'
                    }
                }
            },
            plugins: {
                tooltip: {
                    callbacks: {
                        afterBody: function(context) {
                            const dataPoint = context[0];
                            const details = performanceChart.data.details[dataPoint.dataIndex];
                            if (!details) return '';
                            
                            return [
                                `Sleep: ${details.sleep_duration}h`,
                                `Study: ${details.study_hours}h`,
                                `Stress: ${details.stress_level}/10`,
                                `Extracurricular: ${details.extracurricular_hours}h`,
                                `Social: ${details.social_interaction_hours}h`,
                                `Physical: ${details.physical_activity_hours}h`
                            ];
                        }
                    }
                }
            }
        }
    });
}

function updatePerformanceData(timeRange = 'week') {
    fetch(`/get_performance_data?range=${timeRange}`)
        .then(response => response.json())
        .then(data => {
            // Update chart data
            performanceChart.data.labels = data.labels;
            performanceChart.data.datasets[0].data = data.scores;
            performanceChart.data.details = data.details;
            performanceChart.update();
            
            // Update trends if available
            if (data.trends) {
                updateTrendIndicators(data.trends);
            }
            
            // Update performance change indicators
            if (data.performance_change) {
                updatePerformanceChange(data.performance_change);
            }
        })
        .catch(error => console.error('Error fetching performance data:', error));
}

function updateTrendIndicators(trends) {
    const trendContainer = document.getElementById('trendIndicators');
    if (!trendContainer) return;
    
    let html = '<div class="row g-2">';
    
    // Improving trends
    if (trends.improving.length > 0) {
        html += `
            <div class="col-md-4">
                <div class="card border-success">
                    <div class="card-body">
                        <h6 class="card-title text-success">Improving</h6>
                        <ul class="list-unstyled mb-0">
                            ${trends.improving.map(trend => `<li><i class="bi bi-arrow-up-circle text-success"></i> ${formatTrendName(trend)}</li>`).join('')}
                        </ul>
                    </div>
                </div>
            </div>
        `;
    }
    
    // Declining trends
    if (trends.declining.length > 0) {
        html += `
            <div class="col-md-4">
                <div class="card border-danger">
                    <div class="card-body">
                        <h6 class="card-title text-danger">Needs Attention</h6>
                        <ul class="list-unstyled mb-0">
                            ${trends.declining.map(trend => `<li><i class="bi bi-arrow-down-circle text-danger"></i> ${formatTrendName(trend)}</li>`).join('')}
                        </ul>
                    </div>
                </div>
            </div>
        `;
    }
    
    // Stable trends
    if (trends.stable.length > 0) {
        html += `
            <div class="col-md-4">
                <div class="card border-info">
                    <div class="card-body">
                        <h6 class="card-title text-info">Stable</h6>
                        <ul class="list-unstyled mb-0">
                            ${trends.stable.map(trend => `<li><i class="bi bi-dash-circle text-info"></i> ${formatTrendName(trend)}</li>`).join('')}
                        </ul>
                    </div>
                </div>
            </div>
        `;
    }
    
    html += '</div>';
    trendContainer.innerHTML = html;
}

function updatePerformanceChange(change) {
    const changeContainer = document.getElementById('performanceChange');
    if (!changeContainer) return;
    
    const isPositive = change.absolute > 0;
    const icon = isPositive ? 'bi-arrow-up-circle' : 'bi-arrow-down-circle';
    const color = isPositive ? 'success' : 'danger';
    
    changeContainer.innerHTML = `
        <div class="card border-${color}">
            <div class="card-body">
                <h6 class="card-title">Performance Change</h6>
                <p class="card-text">
                    <i class="bi ${icon} text-${color}"></i>
                    ${Math.abs(change.absolute).toFixed(1)}% (${change.percentage.toFixed(1)}%)
                </p>
            </div>
        </div>
    `;
}

function formatTrendName(trend) {
    return trend.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

function setupEventListeners() {
    // Entry checkbox handling
    const checkboxes = document.querySelectorAll('.entry-checkbox');
    const deleteButton = document.getElementById('deleteSelectedBtn');
    
    checkboxes.forEach(checkbox => {
        checkbox.addEventListener('change', () => {
            const checkedBoxes = document.querySelectorAll('.entry-checkbox:checked');
            deleteButton.disabled = checkedBoxes.length === 0;
        });
    });
    
    // Time range selector
    const rangeSelector = document.getElementById('timeRange');
    if (rangeSelector) {
        rangeSelector.addEventListener('change', (e) => {
            updatePerformanceData(e.target.value);
        });
    }
    
    // Delete confirmation
    const deleteForm = document.getElementById('deleteEntriesForm');
    if (deleteForm) {
        deleteForm.addEventListener('submit', (e) => {
            const checkedBoxes = document.querySelectorAll('.entry-checkbox:checked');
            if (!confirm(`Are you sure you want to delete ${checkedBoxes.length} entries?`)) {
                e.preventDefault();
            }
        });
    }
}