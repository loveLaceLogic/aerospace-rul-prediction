package com.lovelacelogic.rul_api.service;

import java.io.BufferedReader;
import java.io.File;
import java.io.InputStreamReader;
import java.util.Set;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

@Service
public class PythonPredictionService {

    private static final Set<String> ALLOWED_MODELS =
            Set.of("LSTM", "GRU", "SimpleRNN", "RandomForest", "LinearRegression");

    // Set these in src/main/resources/application.properties (no hardcoded personal paths)
    @Value("${rul.project-dir}")
    private String projectDir;

    @Value("${rul.python-executable}")
    private String pythonExecutable;

    public String runPrediction(String modelName) {
        if (!ALLOWED_MODELS.contains(modelName)) {
            throw new IllegalArgumentException("Unknown model: " + modelName);
        }
        try {
            ProcessBuilder pb = new ProcessBuilder(
                    pythonExecutable, "-m", "src.infer_and_generate_workorders", "--model", modelName);
            pb.directory(new File(projectDir));
            // Python progress/errors appear in the Spring Boot console, not in the JSON response
            pb.redirectError(ProcessBuilder.Redirect.INHERIT);

            Process process = pb.start();
            StringBuilder output = new StringBuilder();
            try (BufferedReader reader = new BufferedReader(new InputStreamReader(process.getInputStream()))) {
                String line;
                while ((line = reader.readLine()) != null) {
                    output.append(line).append("\n");
                }
            }

            int exitCode = process.waitFor();
            if (exitCode != 0) {
                throw new IllegalStateException("Prediction script failed (exit code " + exitCode + "). See the Spring Boot console.");
            }
            return output.toString();
        } catch (IllegalStateException e) {
            throw e;
        } catch (Exception e) {
            throw new IllegalStateException("Error running prediction: " + e.getMessage(), e);
        }
    }
}
