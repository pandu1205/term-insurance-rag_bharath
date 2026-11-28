# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Expose the Gradi port (default is 7860)
EXPOSE 7860

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Run the Gradio app when the container launches
# Note: In a real production scenario, OPENAI_API_KEY should be injected via AWS Secrets Manager or App Runner ENV configs
CMD ["python", "12_hr_policy_gradio_chatbot.py"]
