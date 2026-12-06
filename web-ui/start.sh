#!/bin/bash

# Musai Web UI Startup Script

echo "🚀 Starting Musai Web UI..."

# Check if Node.js is installed
if ! command -v node &> /dev/null; then
    echo "❌ Node.js is not installed. Please install Node.js 16+ and try again."
    exit 1
fi

# Check if npm is installed
if ! command -v npm &> /dev/null; then
    echo "❌ npm is not installed. Please install npm and try again."
    exit 1
fi

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8+ and try again."
    exit 1
fi

echo "📦 Installing frontend dependencies..."
cd "$(dirname "$0")"
npm install

echo "🔨 Building React app..."
npm run build

# Create static directory for backend
echo "📁 Setting up static files..."
mkdir -p backend/static
cp -r build/* backend/static/

echo "🐍 Installing backend dependencies..."
cd backend
pip install -r requirements.txt

echo "🌐 Starting backend server..."
echo "📱 Web UI will be available at: http://localhost:8000"
echo "📚 API docs will be available at: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop the server"

python main.py
