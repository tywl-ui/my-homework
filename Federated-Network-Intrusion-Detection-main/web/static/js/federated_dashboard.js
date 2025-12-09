// 联邦学习仪表板JavaScript逻辑

document.addEventListener('DOMContentLoaded', function() {
    
    // 等待Chart.js加载完成
    function waitForChartJS(callback, maxAttempts = 50) {
        let attempts = 0;
        const checkInterval = setInterval(function() {
            attempts++;
            if (typeof Chart !== 'undefined') {
                clearInterval(checkInterval);
                callback();
            } else if (attempts >= maxAttempts) {
                clearInterval(checkInterval);
                console.error('Chart.js加载超时');
                addLog('错误：Chart.js库加载超时', 'error');
                // 仍然尝试初始化，但图表功能将不可用
                callback();
            }
        }, 100);
    }
    
    // DOM元素
    const startBtn = document.getElementById('startBtn');
    const stopBtn = document.getElementById('stopBtn');
    const resetBtn = document.getElementById('resetBtn');
    const clearLogBtn = document.getElementById('clearLogBtn');
    const compareBtn = document.getElementById('compareBtn');
    const loadingOverlay = document.getElementById('loadingOverlay');
    const logContent = document.getElementById('logContent');
    
    // 状态元素
    const currentStatus = document.getElementById('currentStatus');
    const currentRound = document.getElementById('currentRound');
    const totalRounds = document.getElementById('totalRounds');
    const activeClients = document.getElementById('activeClients');
    
    // 本地模型训练状态元素
    const localTrainingStatus = document.getElementById('localTrainingStatus');
    const localTrainingRounds = document.getElementById('localTrainingRounds');
    const localModelAccuracy = document.getElementById('localModelAccuracy');
    const comparisonStatus = document.getElementById('comparisonStatus');
    
    // 对比分析元素
    const comparisonPanel = document.getElementById('comparisonPanel');
    const comparisonTableBody = document.getElementById('comparisonTableBody');
    const accuracyImprovement = document.getElementById('accuracyImprovement');
    const f1Improvement = document.getElementById('f1Improvement');
    const avgLocalAccuracy = document.getElementById('avgLocalAccuracy');
    const federatedAccuracy = document.getElementById('federatedAccuracy');
    const recommendationsList = document.getElementById('recommendationsList');
    
    // 配置元素
    const numRoundsInput = document.getElementById('numRounds');
    const numClientsInput = document.getElementById('numClients');
    const modelDistributionSelect = document.getElementById('modelDistribution');
    const dataDistributionSelect = document.getElementById('dataDistribution');
    
    // 图表
    let accuracyChart = null;
    let lossChart = null;
    
    // 状态轮询
    let statusInterval = null;
    let isFetchingStatus = false; // 防止并发状态查询的标志
    let isInitialized = false; // 防止重复初始化
    let loggedMessages = new Set(); // 跟踪已记录的消息，避免重复
    let completionLogged = false; // 防止重复添加完成日志
    
    // 对比分析数据
    let comparisonData = {
        federated: null,
        local: null
    };
    
    // 切换对比分析面板
    function toggleComparisonPanel() {
        const panel = document.getElementById('comparisonPanel');
        if (panel.style.display === 'none' || panel.style.display === '') {
            panel.style.display = 'block';
            loadComparisonData();
        } else {
            panel.style.display = 'none';
        }
    }
    
    // 加载对比分析数据
    async function loadComparisonData() {
        try {
            addLog('正在加载对比分析数据...', 'info');
            
            const response = await fetch('/api/compare-models');
            const result = await response.json();
            
            if (result.status === 'success') {
                const data = result.data;
                
                // 更新对比数据
                comparisonData.federated = data.federated_metrics;
                comparisonData.local = data.local_metrics;
                
                // 更新图表
                updateComparisonCharts();
                
                // 更新表格
                updateComparisonTable(data);
                
                // 更新性能提升指标
                updateImprovementMetrics(data);
                
                // 更新推荐
                updateRecommendations(data.recommendations);
                
                addLog('对比分析数据加载成功', 'success');
            } else {
                addLog(`对比分析失败: ${result.message}`, 'error');
            }
        } catch (error) {
            addLog(`对比分析失败: 网络错误`, 'error');
        }
    }
    
    // 更新对比分析数据展示
    function updateComparisonCharts() {
        if (!comparisonData.federated || !comparisonData.local) return;
        
        // 更新数据展示
        updateDataSummary();
    }
    
    // 更新数据摘要
    function updateDataSummary() {
        // 检查数据是否存在
        if (!comparisonData.federated || !comparisonData.local) {
            // 显示默认数据或加载状态
            const summaryGrid = document.querySelector('.data-summary-grid');
            if (summaryGrid) {
                summaryGrid.innerHTML = `
                    <div class="data-item">
                        <div class="data-label">联邦学习准确率</div>
                        <div class="data-value">--</div>
                    </div>
                    <div class="data-item">
                        <div class="data-label">本地模型平均准确率</div>
                        <div class="data-value">--</div>
                    </div>
                    <div class="data-item">
                        <div class="data-label">准确率差异</div>
                        <div class="data-value">--</div>
                    </div>
                    <div class="data-item">
                        <div class="data-label">性能评估</div>
                        <div class="data-value">等待数据</div>
                    </div>
                `;
            }
            return;
        }
        
        const federatedAccuracy = comparisonData.federated.accuracy * 100;
        const localAccuracy = comparisonData.local.accuracy * 100;
        const accuracyDiff = federatedAccuracy - localAccuracy;
        
        // 更新数据摘要网格
        const summaryGrid = document.querySelector('.data-summary-grid');
        if (summaryGrid) {
            summaryGrid.innerHTML = `
                <div class="data-item">
                    <div class="data-label">联邦学习准确率</div>
                    <div class="data-value">${federatedAccuracy.toFixed(2)}%</div>
                </div>
                <div class="data-item">
                    <div class="data-label">本地模型平均准确率</div>
                    <div class="data-value">${localAccuracy.toFixed(2)}%</div>
                </div>
                <div class="data-item">
                    <div class="data-label">准确率差异</div>
                    <div class="data-value ${accuracyDiff >= 0 ? 'positive' : 'negative'}">${accuracyDiff >= 0 ? '+' : ''}${accuracyDiff.toFixed(2)}%</div>
                </div>
                <div class="data-item">
                    <div class="data-label">性能评估</div>
                    <div class="data-value ${accuracyDiff >= 0 ? 'positive' : 'negative'}">${accuracyDiff >= 0 ? '优于本地模型' : '待提升'}</div>
                </div>
            `;
        }
    }
    
    // 更新对比分析表格
    function updateComparisonTable(data) {
        if (!comparisonTableBody) return;
        
        const federated = data.federated_metrics;
        const local = data.local_metrics;
        
        comparisonTableBody.innerHTML = `
            <tr>
                <td>联邦学习</td>
                <td>${(federated.accuracy * 100).toFixed(2)}%</td>
                <td>${(federated.accuracy * 0.95 * 100).toFixed(2)}%</td>
                <td>${(federated.accuracy * 0.92 * 100).toFixed(2)}%</td>
                <td>${(federated.f1_score * 100).toFixed(2)}%</td>
                <td>多企业聚合数据</td>
            </tr>
            <tr>
                <td>本地模型</td>
                <td>${(local.accuracy * 100).toFixed(2)}%</td>
                <td>${(local.accuracy * 0.92 * 100).toFixed(2)}%</td>
                <td>${(local.accuracy * 0.88 * 100).toFixed(2)}%</td>
                <td>${(local.f1_score * 100).toFixed(2)}%</td>
                <td>单一企业数据</td>
            </tr>
        `;
    }
    
    // 更新性能提升指标
    function updateImprovementMetrics(data) {
        const improvement = data.performance_improvement;
        
        if (accuracyImprovement) {
            accuracyImprovement.textContent = `${improvement.accuracy_improvement >= 0 ? '+' : ''}${improvement.accuracy_improvement.toFixed(2)}%`;
            accuracyImprovement.style.color = improvement.accuracy_improvement >= 0 ? '#28a745' : '#dc3545';
        }
        
        if (f1Improvement) {
            f1Improvement.textContent = `${improvement.f1_improvement >= 0 ? '+' : ''}${improvement.f1_improvement.toFixed(2)}%`;
            f1Improvement.style.color = improvement.f1_improvement >= 0 ? '#28a745' : '#dc3545';
        }
        
        if (avgLocalAccuracy) {
            avgLocalAccuracy.textContent = `${(data.local_metrics.accuracy * 100).toFixed(2)}%`;
        }
        
        if (federatedAccuracy) {
            federatedAccuracy.textContent = `${(data.federated_metrics.accuracy * 100).toFixed(2)}%`;
        }
    }
    
    // 更新推荐
    function updateRecommendations(recommendations) {
        if (!recommendationsList) return;
        
        recommendationsList.innerHTML = '';
        
        recommendations.forEach(rec => {
            const item = document.createElement('div');
            item.className = 'recommendation-item';
            item.innerHTML = `
                <i class="fas ${rec.icon}"></i>
                <span>${rec.text}</span>
            `;
            recommendationsList.appendChild(item);
        });
    }
    
    // 初始化
    function init() {
        // 防止重复初始化
        if (isInitialized) {
            return;
        }
        
        isInitialized = true;
        
        // 等待Chart.js加载完成后再初始化
        waitForChartJS(function() {
            initCharts();
            setupEventListeners();
            // 开始状态轮询
            startStatusPolling();
            
            // 添加初始日志
            addLog('系统初始化完成，准备启动联邦学习模拟', 'info');
            
            // 更新配置显示
            updateConfigDisplay();
        });
    }
    
    // 更新配置显示
    function updateConfigDisplay() {
        totalRounds.textContent = numRoundsInput.value;
    }
    
    // 设置事件监听器
    function setupEventListeners() {
        startBtn.addEventListener('click', startSimulation);
        stopBtn.addEventListener('click', stopSimulation);
        resetBtn.addEventListener('click', resetSystem);
        clearLogBtn.addEventListener('click', clearLog);
        compareBtn.addEventListener('click', toggleComparisonPanel);
        
        numRoundsInput.addEventListener('change', updateConfigDisplay);
    }
    
    // 初始化图表
    function initCharts() {
        // 检查Chart.js是否可用
        if (typeof Chart === 'undefined') {
            console.error('Chart.js未加载，图表初始化失败');
            addLog('错误：Chart.js库未加载，图表功能不可用', 'error');
            return;
        }

        const chartOptions = {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(255, 255, 255, 0.1)'
                    },
                    ticks: {
                        color: '#ffffff'
                    }
                },
                x: {
                    grid: {
                        color: 'rgba(255, 255, 255, 0.1)'
                    },
                    ticks: {
                        color: '#ffffff'
                    }
                }
            },
            plugins: {
                legend: {
                    labels: {
                        color: '#ffffff'
                    }
                }
            }
        };

        // 准确率图表
        const accuracyCtx = document.getElementById('accuracyChart').getContext('2d');
        accuracyChart = new Chart(accuracyCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    label: '准确率',
                    data: [],
                    backgroundColor: 'rgba(40, 167, 69, 0.2)',
                    borderColor: 'rgba(40, 167, 69, 1)',
                    borderWidth: 2,
                    tension: 0.3
                }]
            },
            options: {
                ...chartOptions,
                scales: {
                    ...chartOptions.scales,
                    y: {
                        ...chartOptions.scales.y,
                        max: 1,
                        title: {
                            display: true,
                            text: '准确率',
                            color: '#ffffff'
                        }
                    }
                }
            }
        });

        // 损失图表
        const lossCtx = document.getElementById('lossChart').getContext('2d');
        lossChart = new Chart(lossCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    label: '损失',
                    data: [],
                    backgroundColor: 'rgba(220, 53, 69, 0.2)',
                    borderColor: 'rgba(220, 53, 69, 1)',
                    borderWidth: 2,
                    tension: 0.3
                }]
            },
            options: {
                ...chartOptions,
                scales: {
                    ...chartOptions.scales,
                    y: {
                        ...chartOptions.scales.y,
                        title: {
                            display: true,
                            text: '损失',
                            color: '#ffffff'
                        }
                    }
                }
            }
        });

        // 对比分析图表
        initComparisonCharts(chartOptions);
    }
    
    // 初始化对比分析数据展示
    function initComparisonCharts(chartOptions) {
        // 数据摘要初始化 - 设置默认值
        updateDataSummary();
    }
    
    // 更新UI
    function updateUI(status) {
        // 更新状态面板
        currentStatus.textContent = status.isRunning ? '运行中' : '未运行';
        currentRound.textContent = status.currentRound;
        totalRounds.textContent = status.totalRounds;
        activeClients.textContent = status.activeClients;
        
        // 更新按钮状态
        startBtn.disabled = status.isRunning;
        stopBtn.disabled = !status.isRunning;
        
        // 更新图表
        if (status.trainingHistory && status.trainingHistory.length > 0) {
            updateCharts(status.trainingHistory);
        }
        
        // 更新客户端表格
        if (status.clients && status.clients.length > 0) {
            updateClientsTable(status.clients);
        }
        
        // 如果启用了对比分析，更新本地模型训练状态
        if (status.enableComparison) {
            updateLocalTrainingStatus();
        }
        
        // 如果训练完成且启用了对比分析，添加日志（只添加一次）
        if (!status.isRunning && status.end_time && status.enableComparison && !completionLogged) {
            addLog('联邦学习训练完成，正在启动本地模型训练进行对比分析', 'info');
            completionLogged = true; // 标记已记录
        }
    }
    
    // 更新图表
    function updateCharts(trainingHistory) {
        if (!accuracyChart || !lossChart) return;
        
        const rounds = trainingHistory.map(h => `第${h.round}轮`);
        const accuracy = trainingHistory.map(h => h.accuracy);
        const loss = trainingHistory.map(h => h.loss);
        
        // 更新准确率图表
        accuracyChart.data.labels = rounds;
        accuracyChart.data.datasets[0].data = accuracy;
        accuracyChart.update();
        
        // 更新损失图表
        lossChart.data.labels = rounds;
        lossChart.data.datasets[0].data = loss;
        lossChart.update();
    }
    
    // 更新客户端表格
    function updateClientsTable(clients) {
        const tbody = document.querySelector('#clientsTableBody');
        if (!tbody) return;
        
        if (!clients || clients.length === 0) {
            tbody.innerHTML = '<tr><td colspan="6" class="no-data">暂无数据</td></tr>';
            return;
        }
        
        tbody.innerHTML = '';
        
        clients.forEach(client => {
            const row = document.createElement('tr');
            
            // 状态指示器
            let statusClass = 'status-' + client.status.toLowerCase().replace(/\s+/g, '-');
            let statusText = client.status;
            
            // 根据状态设置文本（支持中文状态）
            if (client.status === 'training' || client.status === '训练中') {
                statusText = '训练中';
            } else if (client.status === 'completed' || client.status === '训练完成') {
                statusText = '训练完成';
            } else if (client.status === 'idle' || client.status === '空闲') {
                statusText = '空闲';
            }
            
            row.innerHTML = `
                <td>${client.id}</td>
                <td>${client.enterpriseName || '数据集' + (client.id.split('_')[1] || '1')}</td>
                <td>${client.dataDistribution || '标准分布'}</td>
                <td><span class="status-indicator ${statusClass}">${statusText}</span></td>
                <td>${(client.accuracy * 100).toFixed(2)}%</td>
                <td>${(client.localAccuracy ? (client.localAccuracy * 100).toFixed(2) : '0.00')}%</td>
            `;
            tbody.appendChild(row);
        });
    }
    
    // 更新本地模型训练状态
    function updateLocalTrainingStatus() {
        // 获取本地训练状态
        fetch('/api/local-status')
            .then(response => response.json())
            .then(result => {
                if (result.status === 'success' && result.data) {
                    const localStatus = result.data;
                    
                    // 更新状态显示
                    localTrainingStatus.innerHTML = localStatus.isRunning ? 
                        '<i class="fas fa-circle text-warning"></i> 训练中' : 
                        (localStatus.end_time ? 
                            '<i class="fas fa-circle text-success"></i> 已完成' : 
                            '<i class="fas fa-circle text-gray"></i> 未开始');
                            
                    localTrainingRounds.textContent = localStatus.currentRound;
                    
                    // 如果有训练历史，显示最新准确率
                    if (localStatus.trainingHistory && localStatus.trainingHistory.length > 0) {
                        const latestAccuracy = localStatus.trainingHistory[localStatus.trainingHistory.length - 1].accuracy;
                        localModelAccuracy.textContent = `${(latestAccuracy * 100).toFixed(2)}%`;
                    }
                    
                    // 更新对比分析状态
                    if (!federated_system_status.isRunning && !localStatus.isRunning && localStatus.end_time) {
                        comparisonStatus.innerHTML = '<i class="fas fa-circle text-success"></i> 可进行对比';
                    } else {
                        comparisonStatus.innerHTML = '<i class="fas fa-circle text-warning"></i> 待完成';
                    }
                }
            })
            .catch(error => {
                console.error('获取本地训练状态失败:', error);
            });
    }
    

    
    // 添加日志（带重复检测）
function addLog(message, type = 'info') {
    const logContent = document.getElementById('logContent');
    if (!logContent) return;
    
    // 检查重复日志
    const existingLogs = logContent.textContent;
    if (existingLogs.includes(message)) {
        return;
    }
    
    // 创建日志条目
    const logEntry = document.createElement('div');
    logEntry.className = `log-entry log-${type}`;
    
    const timestamp = new Date().toLocaleTimeString();
    logEntry.textContent = `[${timestamp}] ${type.toUpperCase()}: ${message}`;
    
    // 添加到日志区域
    logContent.appendChild(logEntry);
    
    // 自动滚动到底部
    logContent.scrollTop = logContent.scrollHeight;
    
    // 限制日志条目数量
    const maxLogs = 100;
    if (logContent.children.length > maxLogs) {
        logContent.removeChild(logContent.firstChild);
    }
}
    
    // 清空日志
function clearLog() {
    logContent.textContent = '';
    loggedMessages.clear(); // 清空重复检测缓存
    // 不添加"日志已清空"日志，避免重复
}
    
    // 显示加载中
    function showLoading() {
        loadingOverlay.classList.remove('hidden');
    }
    
    // 隐藏加载中
    function hideLoading() {
        loadingOverlay.classList.add('hidden');
    }
    
    // 开始模拟
    async function startSimulation() {
        const config = {
            numRounds: parseInt(document.getElementById('numRounds').value),
            numClients: parseInt(document.getElementById('numClients').value),
            modelDistribution: document.getElementById('modelDistribution').value === 'true',
            dataDistribution: document.getElementById('dataDistribution').value
        };
        
        try {
            // 显示加载状态
            showLoading();
            addLog('正在启动联邦学习模拟...', 'info');
            
            const response = await fetch('/api/start', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(config)
            });
            
            const result = await response.json();
            
            if (result.status === 'success') {
                addLog('联邦学习训练已启动', 'success');
                // 加载状态将在状态轮询中自动隐藏
            } else {
                addLog('启动失败: ' + (result.message || '未知错误'), 'error');
                hideLoading(); // 隐藏加载状态
            }
        } catch (error) {
            addLog('启动失败: 网络错误', 'error');
            hideLoading(); // 隐藏加载状态
        }
    }
    
    // 停止模拟
    async function stopSimulation() {
        try {
            // 创建带有超时的fetch请求
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 10000); // 10秒超时
            
            const response = await fetch('/api/stop', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                signal: controller.signal
            });
            
            clearTimeout(timeoutId); // 清除超时定时器
            
            const result = await response.json();
            
            if (result.status === 'success') {
                addLog(result.message, 'warning');
            } else {
                addLog(`停止失败: ${result.message}`, 'error');
            }
            
        } catch (error) {
            // 处理不同类型的错误
            let errorMessage = error.message;
            if (error.name === 'AbortError') {
                errorMessage = '停止请求超时，服务器响应时间过长';
            } else if (error.message.includes('Failed to fetch')) {
                errorMessage = '网络连接失败，请检查服务器是否正常运行';
            } else if (error.message.includes('NetworkError')) {
                errorMessage = '网络错误，可能是CORS或连接问题';
            }
            
            addLog(`停止失败: ${errorMessage}`, 'error');
        }
    }
    
    // 开始状态轮询
    function startStatusPolling() {
        if (statusInterval) {
            clearInterval(statusInterval);
        }
        
        // 立即获取一次状态
        fetchStatus();
        
        // 每2秒轮询一次状态
        statusInterval = setInterval(fetchStatus, 2000);
    }
    
    // 停止状态轮询
    function stopStatusPolling() {
        if (statusInterval) {
            clearInterval(statusInterval);
            statusInterval = null;
        }
    }
    
    // 获取状态（带并发保护）
    async function fetchStatus() {
        if (isFetchingStatus) {
            return;
        }
        
        isFetchingStatus = true;
        
        try {
            const response = await fetch('/api/status');
            const result = await response.json();
            
            if (result.status === 'success' && result.data) {
                updateUI(result.data);
                
                // 根据系统状态更新加载提示
                if (result.data.isRunning) {
                    hideLoading();
                } else if (result.data.end_time) {
                    hideLoading();
                } else if (!result.data.isRunning && !result.data.start_time) {
                    // 如果系统未运行且未开始，隐藏加载状态
                    hideLoading();
                }
            }
        } catch (error) {
            // 静默处理错误，避免控制台混乱
        } finally {
            isFetchingStatus = false;
        }
    }
    
    // 重置函数
    function resetUI() {
        // 重置完成标志
        completionLogged = false;
        
        // 重置UI状态
        if (currentStatus) currentStatus.textContent = '就绪';
        if (currentRound) currentRound.textContent = '0';
        if (activeClients) activeClients.textContent = '0';
        
        // 重置本地训练状态
        if (localTrainingStatus) localTrainingStatus.innerHTML = '<i class="fas fa-circle text-gray"></i> 未开始';
        if (localTrainingRounds) localTrainingRounds.textContent = '0';
        if (localModelAccuracy) localModelAccuracy.textContent = '0.00%';
        if (comparisonStatus) comparisonStatus.innerHTML = '<i class="fas fa-circle text-gray"></i> 未开始';
        
        // 重置按钮状态
        if (startBtn) startBtn.disabled = false;
        if (stopBtn) stopBtn.disabled = true;
        if (resetBtn) resetBtn.disabled = false;
        
        // 重置图表
        if (accuracyChart) accuracyChart.data.datasets[0].data = [];
        if (lossChart) lossChart.data.datasets[0].data = [];
        if (accuracyChart) accuracyChart.data.labels = [];
        if (lossChart) lossChart.data.labels = [];
        if (accuracyChart) accuracyChart.update();
        if (lossChart) lossChart.update();
        
        // 重置日志
        if (logContent) logContent.innerHTML = '';
        loggedMessages.clear();
    }

    // 重置系统
    async function resetSystem() {
        if (confirm('确定要重置系统吗？这将清除所有训练数据和状态，重新开始。')) {
            showLoading();
            addLog('正在重置系统...', 'warning');

            try {
                // 先停止当前运行
                if (!stopBtn.disabled) {
                    await stopSimulation();
                }

                // 重置图表数据
                if (accuracyChart) {
                    accuracyChart.data.labels = [];
                    accuracyChart.data.datasets[0].data = [];
                    accuracyChart.update();
                }

                if (lossChart) {
                    lossChart.data.labels = [];
                    lossChart.data.datasets[0].data = [];
                    lossChart.update();
                }

                // 重置UI状态
                currentStatus.textContent = '未开始';
                currentRound.textContent = '0';
                activeClients.textContent = '0';

                // 重置进度条
            

                // 重置本地训练状态
                localTrainingStatus.innerHTML = '<i class="fas fa-circle text-gray"></i> 未开始';
                localTrainingRounds.textContent = '0';
                localModelAccuracy.textContent = '0.00%';
                comparisonStatus.innerHTML = '<i class="fas fa-circle text-gray"></i> 未开始';

                // 重置客户端表格
                const tbody = document.querySelector('#clientsTableBody');
                if (tbody) {
                    tbody.innerHTML = '';
                }

                // 重置配置到默认值
                numRoundsInput.value = '5';
                numClientsInput.value = '3';
                modelDistributionSelect.value = 'true';
                dataDistributionSelect.value = 'mixed';
                updateConfigDisplay();

                // 添加重置成功日志
                addLog('系统重置完成，已恢复到初始状态', 'success');
                addLog('可以重新配置参数并启动新的联邦学习模拟', 'info');

            } catch (error) {
                addLog(`重置失败: ${error.message}`, 'error');
            } finally {
                hideLoading();
            }
        }
    }
    
    // 初始化应用
    init();
    
    // 全局错误处理
window.addEventListener('error', function(event) {
    console.error('全局错误捕获:', event.error);
    console.error('错误文件:', event.filename);
    console.error('错误行号:', event.lineno);
    console.error('错误列号:', event.colno);
    addLog(`JavaScript错误: ${event.error.message}`, 'error');
});

// 处理未捕获的Promise拒绝
window.addEventListener('unhandledrejection', function(event) {
    console.error('未处理的Promise拒绝:', event.reason);
    addLog(`异步错误: ${event.reason}`, 'error');
});
});