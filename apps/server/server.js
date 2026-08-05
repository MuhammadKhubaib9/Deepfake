const express = require('express');
const multer = require('multer');
const cors = require('cors');
const axios = require('axios');
const FormData = require('form-data');
const fs = require('fs');
const path = require('path');

const app = express();
const PORT = 3000;
const PYTHON_API = 'http://localhost:8000';

app.use(cors());
app.use(express.json());

const storage = multer.diskStorage({
    destination: (req, file, cb) => {
        const uploadDir = path.join(__dirname, 'uploads');
        if (!fs.existsSync(uploadDir)) fs.mkdirSync(uploadDir);
        cb(null, uploadDir);
    },
    filename: (req, file, cb) => {
        cb(null, Date.now() + '-' + file.originalname);
    }
});

const upload = multer({ 
    storage,
    limits: { fileSize: 100 * 1024 * 1024 }, // 100MB
    fileFilter: (req, file, cb) => {
        const allowed = ['.mp4','.avi','.mov','.jpg','.jpeg','.png','.webp'];
        const ext = path.extname(file.originalname).toLowerCase();
        cb(null, allowed.includes(ext));
    }
});

// Proxy to Python FastAPI
app.post('/api/detect', upload.single('file'), async (req, res) => {
    try {
        if (!req.file) return res.status(400).json({ error: 'No file uploaded' });
        
        const form = new FormData();
        form.append('file', fs.createReadStream(req.file.path), req.file.originalname);
        
        const response = await axios.post(`${PYTHON_API}/predict`, form, {
            headers: form.getHeaders(),
            timeout: 60000
        });
        
        // Cleanup
        fs.unlinkSync(req.file.path);
        
        res.json(response.data);
    } catch (err) {
        console.error(err);
        res.status(500).json({ error: 'Detection failed', detail: err.message });
    }
});

app.get('/api/health', async (req, res) => {
    try {
        const response = await axios.get(`${PYTHON_API}/health`);
        res.json(response.data);
    } catch (err) {
        res.status(503).json({ error: 'Python service unavailable' });
    }
});

app.listen(PORT, () => {
    console.log(`DeepShield Node.js server running on port ${PORT}`);
    console.log(`Proxying inference to Python API at ${PYTHON_API}`);
});
