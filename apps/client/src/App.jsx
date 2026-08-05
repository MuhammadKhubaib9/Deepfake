import React, { useState, useCallback } from 'react';
import './styles/main.css';

function App() {
    const [file, setFile] = useState(null);
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [dragActive, setDragActive] = useState(false);

    const handleDrag = (e) => {
        e.preventDefault();
        e.stopPropagation();
        setDragActive(e.type === 'dragenter' || e.type === 'dragover');
    };

    const handleDrop = (e) => {
        e.preventDefault();
        e.stopPropagation();
        setDragActive(false);
        if (e.dataTransfer.files?.[0]) setFile(e.dataTransfer.files[0]);
    };

    const handleDetect = async () => {
        if (!file) return;
        setLoading(true);
        
        const formData = new FormData();
        formData.append('file', file);
        
        try {
            const res = await fetch('/api/detect', {
                method: 'POST',
                body: formData
            });
            const data = await res.json();
            setResult(data);
        } catch (err) {
            alert('Detection failed: ' + err.message);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="app">
            <header className="header">
                <div className="logo">◈ DeepShield</div>
                <nav>
                    <a href="#detect">Detect</a>
                    <a href="#about">About</a>
                </nav>
            </header>

            <section className="hero">
                <h1>DeepShield Signal Lab</h1>
                <p>Multi-modal deepfake detection using frequency analysis, geometric landmarks, and temporal consistency.</p>
            </section>

            <section className="upload-section" id="detect">
                <div 
                    className={`dropzone ${dragActive ? 'active' : ''}`}
                    onDragEnter={handleDrag}
                    onDragOver={handleDrag}
                    onDragLeave={handleDrag}
                    onDrop={handleDrop}
                >
                    <input 
                        type="file" 
                        id="file" 
                        accept="image/*,video/*"
                        onChange={(e) => setFile(e.target.files?.[0])}
                    />
                    <label htmlFor="file">
                        {file ? file.name : 'Drop image/video here or click to browse'}
                    </label>
                </div>
                
                <button 
                    className="detect-btn" 
                    onClick={handleDetect}
                    disabled={!file || loading}
                >
                    {loading ? 'Analyzing...' : 'Analyze'}
                </button>
            </section>

            {result && (
                <section className="results">
                    <div className={`verdict ${result.verdict === 'FAKE' ? 'fake' : 'real'}`}>
                        <h2>{result.verdict}</h2>
                        <div className="score">Confidence: {(result.ensemble_score * 100).toFixed(1)}%</div>
                    </div>
                    
                    <div className="breakdown">
                        <h3>Per-Model Analysis</h3>
                        {Object.entries(result.per_model_scores).map(([name, score]) => (
                            <div key={name} className="model-bar">
                                <span>{name}</span>
                                <div className="bar-bg">
                                    <div 
                                        className="bar-fill" 
                                        style={{width: `${score * 100}%`}}
                                    />
                                </div>
                                <span>{(score * 100).toFixed(1)}%</span>
                            </div>
                        ))}
                    </div>
                </section>
            )}

            <section className="about" id="about">
                <h2>About DeepShield</h2>
                <p>Final Year Project by <strong>Khubaib</strong> & <strong>Tehzeeb-ul-Hassan</strong></p>
                <p>Supervisor: M. Adeel Mustafa</p>
                <p>Institute for Art and Culture, School of Informatics and Robotics, Lahore</p>
                <div className="tech-stack">
                    <span>PyTorch</span>
                    <span>EfficientNet</span>
                    <span>ViT</span>
                    <span>ConvNeXt</span>
                    <span>Node.js</span>
                    <span>React</span>
                </div>
            </section>
        </div>
    );
}

export default App;
