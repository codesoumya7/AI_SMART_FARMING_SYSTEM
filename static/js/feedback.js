let currentRating = 0;
let isCorrect = null;

function submitFeedback(rating) {
    currentRating = rating;
    sendFeedback();
}

function markCorrect(value) {
    isCorrect = value;
    sendFeedback();
}

function sendFeedback() {
    if (currentRating === 0 || isCorrect === null) return;

    fetch('/submit_feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            rating: currentRating,
            correct: isCorrect,
            user_input: window.lastUserInput,
            ai_response: window.lastAIResponse
        })
    })
    .then(res => res.json())
    .then(data => {
        alert("Feedback saved ✅");
    });
}
