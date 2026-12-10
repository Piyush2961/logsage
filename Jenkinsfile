// LogSage's own pipeline, and the reference for wiring LogSage into any Jenkins job:
// when a build fails, the `post { failure { ... } }` block fetches this build's console log
// from Jenkins, triages it and archives the report next to the build.
//
// Agent needs: uv. Jenkins credentials (Manage Jenkins -> Credentials):
//   anthropic-api-key    Secret text: ANTHROPIC_API_KEY (cache hits work without it)
//   logsage-jenkins-api  Username + API token LogSage uses to read the console log
// Optional: LOGSAGE_MONGO_URL in the job environment, so `--store` adds the run to the
// history the REST API and MCP tools read.
pipeline {
    agent any
    options {
        timestamps()
        timeout(time: 30, unit: 'MINUTES')
    }
    environment {
        UV_NO_PROGRESS = '1'
    }
    stages {
        stage('Setup') {
            steps { sh 'uv sync --frozen' }
        }
        stage('Lint') {
            steps { sh 'uv run ruff check . && uv run ruff format --check .' }
        }
        stage('Type check') {
            steps { sh 'uv run mypy' }
        }
        stage('Unit tests') {
            steps { sh 'uv run pytest -q -m "not integration" --junitxml=reports/junit.xml' }
            post { always { junit allowEmptyResults: true, testResults: 'reports/junit.xml' } }
        }
    }
    post {
        failure {
            script {
                // Triage must never hide the original failure: errors here are only logged.
                try {
                    withCredentials([
                        string(credentialsId: 'anthropic-api-key', variable: 'ANTHROPIC_API_KEY'),
                        usernamePassword(credentialsId: 'logsage-jenkins-api',
                                         usernameVariable: 'LOGSAGE_JENKINS_USER',
                                         passwordVariable: 'LOGSAGE_JENKINS_TOKEN'),
                    ]) {
                        withEnv(["LOGSAGE_JENKINS_URL=${env.JENKINS_URL}"]) {
                            sh '''
                                uv run logsage triage --source jenkins --run "$BUILD_NUMBER" \
                                    --job "$JOB_NAME" --out reports/logsage-triage.json --store
                            '''
                        }
                    }
                } catch (err) {
                    echo "LogSage triage failed: ${err}"
                }
            }
            archiveArtifacts artifacts: 'reports/logsage-triage.json', allowEmptyArchive: true
        }
    }
}
