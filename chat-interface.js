document.addEventListener('DOMContentLoaded', function() {
    // DOM Elements
    const chatIcon = document.getElementById('chat-icon');
    const chatContainer = document.querySelector('.chat-container');
    const closeBtn = document.getElementById('close-btn');
    const refreshBtn = document.getElementById('refresh-btn');
    const chatMessages = document.getElementById('chat-messages');
    const userInput = document.getElementById('user-input');
    const sendButton = document.getElementById('send-button');
    const voiceButton = document.getElementById('voice-button');
    const speakToggle = document.getElementById('speak-toggle');
    const notificationBadge = document.querySelector('.notification-badge');

    // State
    let isListening = false;
    let recognition;
    let unreadMessages = 0;
    let chatVisible = false;
    let currentUtterance = null;

    initChat();

    // Events
    chatIcon.addEventListener('click', toggleChat);
    closeBtn.addEventListener('click', closeChat);
    refreshBtn.addEventListener('click', refreshChat);
    sendButton.addEventListener('click', sendMessage);
    userInput.addEventListener('keypress', function(e) {
        if (e.key === 'Enter') sendMessage();
    });
    voiceButton.addEventListener('click', toggleVoiceRecognition);
    speakToggle.addEventListener('change', handleSpeakToggle);

    // Conversation storage (sessionStorage for anonymity; cleared when tab closes)
    function getConversation() {
        try {
            const raw = sessionStorage.getItem('chat_conversation');
            return raw ? JSON.parse(raw) : [];
        } catch (e) {
            return [];
        }
    }

    function saveConversation(conv) {
        try {
            sessionStorage.setItem('chat_conversation', JSON.stringify(conv || []));
        } catch (e) {
            // ignore storage errors
        }
    }

    function appendToConversation(role, content) {
        const conv = getConversation();
        conv.push({ role: role, content: content });
        const MAX_TURNS = 12;
        const truncated = conv.slice(-MAX_TURNS);
        saveConversation(truncated);
    }

    function clearConversation() {
        sessionStorage.removeItem('chat_conversation');
    }

    function initChat() {
        clearConversation(); // start fresh when the page loads (optional)
        resetChatToWelcome();
    }

    function resetChatToWelcome() {
        chatMessages.innerHTML = `
            <div class="welcome-message">
                <div class="avatar bot-avatar">
                    <i class="fas fa-robot"></i>
                </div>
                <div class="message-content">
                    <div class="message bot-message">
                        <div class="message-text">Hello! I'm here to listen. Share what's on your mind — this chat is anonymous.</div>
                        <div class="message-time">Just now</div>
                    </div>
                </div>
            </div>
        `;
        scrollToBottom();
    }

    function toggleChat() {
        chatVisible = !chatVisible;
        chatContainer.classList.toggle('visible');
        if (chatVisible) {
            unreadMessages = 0;
            updateNotificationBadge();
        }
    }

    function closeChat() {
        chatVisible = false;
        chatContainer.classList.remove('visible');
        stopSpeech();
    }

    function refreshChat() {
        refreshBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i>';
        stopSpeech();

        // Clear only client-side conversation
        clearConversation();

        setTimeout(() => {
            resetChatToWelcome();
            refreshBtn.innerHTML = '<i class="fas fa-sync-alt"></i>';
        }, 400);
    }

    async function sendMessage() {
        const messageText = userInput.value.trim();
        if (!messageText) return;

        stopSpeech();
        addMessageToChat(messageText, 'user');

        // Append locally before sending
        appendToConversation('user', messageText);

        showTypingIndicator();

        try {
            const conversation = getConversation();
            const resp = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: messageText, conversation: conversation })
            });
            const data = await resp.json();

            if (data && data.success) {
                // Add assistant turn locally
                appendToConversation('assistant', data.response || '');
                addMessageToChat(data, 'bot');
            } else if (data && data.response) {
                appendToConversation('assistant', data.response || '');
                addMessageToChat(data.response, 'bot');
            } else {
                addMessageToChat("Sorry, I couldn't get a response. Please try again.", 'bot');
            }
        } catch (err) {
            console.error(err);
            addMessageToChat("Network error. Please check your connection.", 'bot');
        } finally {
            hideTypingIndicator();
            userInput.value = '';
            scrollToBottom();
        }
    }

    function addMessageToChat(content, sender) {
        const now = new Date();
        const timeString = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

        const messageRow = document.createElement('div');
        messageRow.className = `message-row ${sender}-row`;

        const avatar = document.createElement('div');
        avatar.className = `avatar ${sender}-avatar`;
        avatar.innerHTML = sender === 'user' ? '<i class="fas fa-user"></i>' : '<i class="fas fa-robot"></i>';

        const messageContent = document.createElement('div');
        messageContent.className = 'message-content';

        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}-message`;

        const messageText = document.createElement('div');
        messageText.className = 'message-text';

        if (typeof content === 'object' && content !== null && sender === 'bot') {
            const p = document.createElement('div');
            p.textContent = content.response || '';
            messageText.appendChild(p);

            const meta = document.createElement('div');
            meta.style.marginTop = '8px';
            meta.style.fontSize = '12px';
            meta.style.color = '#495057';
            meta.innerHTML = `<strong>Stress:</strong> ${content.stress_level || 'Unknown'} &nbsp; • &nbsp; <strong>Emotion:</strong> ${content.emotion || 'Unknown'}`;
            messageText.appendChild(meta);

            if (content.is_crisis && content.safety) {
                const safety = document.createElement('div');
                safety.style.marginTop = '8px';
                safety.style.fontSize = '13px';
                safety.style.color = 'var(--danger-color)';
                const helpline = content.safety.helpline ? (content.safety.helpline.phone + ' — ' + (content.safety.helpline.text || '')) : 'Contact local services';
                safety.innerHTML = `<strong>Safety:</strong> ${content.safety.message}<div style="font-size:12px;color:#333;margin-top:6px;">Helpline: ${helpline}</div>`;
                messageText.appendChild(safety);
            }
        } else {
            messageText.textContent = content;
        }

        const messageTime = document.createElement('div');
        messageTime.className = 'message-time';
        messageTime.textContent = timeString;

        messageDiv.appendChild(messageText);
        messageDiv.appendChild(messageTime);
        messageContent.appendChild(messageDiv);

        if (sender === 'user') {
            messageRow.appendChild(messageContent);
            messageRow.appendChild(avatar);
        } else {
            messageRow.appendChild(avatar);
            messageRow.appendChild(messageContent);

            if (speakToggle && speakToggle.checked) {
                const textToSpeak = (typeof content === 'object' && content.response) ? content.response : (content || '');
                speakText(textToSpeak);
            }

            if (!chatVisible) {
                unreadMessages++;
                updateNotificationBadge();
            }
        }

        chatMessages.appendChild(messageRow);
        scrollToBottom();
    }

    function showTypingIndicator() {
        const typingIndicator = document.createElement('div');
        typingIndicator.className = 'message-row bot-row';
        typingIndicator.id = 'typing-indicator';

        const avatar = document.createElement('div');
        avatar.className = 'avatar bot-avatar';
        avatar.innerHTML = '<i class="fas fa-robot"></i>';

        const typingContent = document.createElement('div');
        typingContent.className = 'typing-indicator';

        for (let i = 0; i < 3; i++) {
            const dot = document.createElement('div');
            dot.className = 'typing-dot';
            typingContent.appendChild(dot);
        }

        typingIndicator.appendChild(avatar);
        typingIndicator.appendChild(typingContent);
        chatMessages.appendChild(typingIndicator);
        scrollToBottom();
    }

    function hideTypingIndicator() {
        const typingIndicator = document.getElementById('typing-indicator');
        if (typingIndicator) typingIndicator.remove();
    }

    function updateNotificationBadge() {
        if (unreadMessages > 0) {
            notificationBadge.textContent = unreadMessages;
            notificationBadge.classList.remove('hidden');
        } else {
            notificationBadge.classList.add('hidden');
        }
    }

    function scrollToBottom() {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    // Voice recognition and TTS helpers
    function toggleVoiceRecognition() {
        if (!isListening) startVoiceRecognition(); else stopVoiceRecognition();
    }

    function startVoiceRecognition() {
        if (!('webkitSpeechRecognition' in window)) {
            addMessageToChat("Your browser doesn't support speech recognition. Try Chrome or Edge.", 'bot');
            return;
        }
        recognition = new webkitSpeechRecognition();
        recognition.continuous = false;
        recognition.interimResults = false;

        recognition.onstart = function() {
            isListening = true;
            voiceButton.classList.add('listening');
            userInput.placeholder = "Listening...";
        };

        recognition.onresult = function(event) {
            const transcript = event.results[0][0].transcript;
            userInput.value = transcript;
            voiceButton.classList.remove('listening');
            isListening = false;
            userInput.placeholder = "Type your message...";
        };

        recognition.onerror = function(event) {
            console.error('Speech recognition error', event.error);
            voiceButton.classList.remove('listening');
            isListening = false;
            userInput.placeholder = "Type your message...";
            if (event.error === 'not-allowed') {
                addMessageToChat("Please allow microphone access to use voice input.", 'bot');
            }
        };

        recognition.onend = function() {
            if (isListening) {
                voiceButton.classList.remove('listening');
                isListening = false;
                userInput.placeholder = "Type your message...";
            }
        };

        recognition.start();
    }

    function stopVoiceRecognition() {
        if (recognition) recognition.stop();
        isListening = false;
        voiceButton.classList.remove('listening');
        userInput.placeholder = "Type your message...";
    }

    function speakText(text) {
        if ('speechSynthesis' in window) {
            stopSpeech();
            const ut = new SpeechSynthesisUtterance(text);
            ut.rate = 1;
            ut.pitch = 1;
            ut.volume = 1;
            const voices = window.speechSynthesis.getVoices();
            const preferred = ['Zira', 'Google UK English Female', 'Microsoft Hazel'];
            const v = voices.find(v => preferred.some(n => v.name.includes(n))) || null;
            if (v) ut.voice = v;
            ut.onend = () => { currentUtterance = null; };
            ut.onerror = () => { currentUtterance = null; };
            currentUtterance = ut;
            window.speechSynthesis.speak(ut);
        }
    }

    function stopSpeech() {
        if ('speechSynthesis' in window && window.speechSynthesis.speaking) {
            window.speechSynthesis.cancel();
            currentUtterance = null;
        }
    }

    function handleSpeakToggle() {
        if (speakToggle.checked) {
            const lastBotMessage = document.querySelector('.bot-row:last-child .message-text');
            if (lastBotMessage) speakText(lastBotMessage.textContent);
        } else {
            stopSpeech();
        }
    }
});