import React from 'react';
import MusaiDashboard from './components/MusaiDashboard';
import './index.css';

function App() {
    const handleNewRequest = (request: string) => {
        console.log('New request:', request);
        // Here you would typically send the request to your backend
        // For now, we'll just log it
    };

    const handleConnect = () => {
        console.log('Connecting to Musai backend...');
        // Here you would establish WebSocket connection
    };

    const handleDisconnect = () => {
        console.log('Disconnecting from Musai backend...');
        // Here you would close WebSocket connection
    };

    return (
        <div className="App">
            <MusaiDashboard
                onNewRequest={handleNewRequest}
                onConnect={handleConnect}
                onDisconnect={handleDisconnect}
            />
        </div>
    );
}

export default App;
