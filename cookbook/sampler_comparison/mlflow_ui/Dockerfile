# Rebuild only the MLflow 3.18 UI, with the exact upstream DSPy 3.5 fix.
# https://github.com/mlflow/mlflow/pull/27909
FROM node:24.14.0-bookworm@sha256:5a593d74b632d1c6f816457477b6819760e13624455d587eef0fa418c8d0777b AS ui

# Sparse checkout keeps the build limited to the release's frontend sources.
RUN git init /source \
    && git -C /source remote add origin https://github.com/mlflow/mlflow.git \
    && git -C /source sparse-checkout init --cone \
    && git -C /source sparse-checkout set mlflow/server/js \
    && git -C /source fetch --depth=1 --filter=blob:none origin ba41106d110b67096384da12b6b85473457598db \
    && git -C /source checkout --detach FETCH_HEAD

ADD --checksum=sha256:00fb58a9b6bbb45c82cd97deaaea7049a31892221301721d9acf10efb4115423 \
    https://raw.githubusercontent.com/mlflow/mlflow/1cd67dd4fa89283d2253353f05d021f959e57fab/mlflow/server/js/src/shared/web-shared/model-trace-explorer/chat-utils/dspy.ts \
    /source/mlflow/server/js/src/shared/web-shared/model-trace-explorer/chat-utils/dspy.ts
ADD --checksum=sha256:983b3e998297b25a693267ab7999cd8eed3050a53cdcfe89d0917c6c5a7db990 \
    https://raw.githubusercontent.com/mlflow/mlflow/1cd67dd4fa89283d2253353f05d021f959e57fab/mlflow/server/js/src/shared/web-shared/model-trace-explorer/chat-utils/dspy.test.ts \
    /source/mlflow/server/js/src/shared/web-shared/model-trace-explorer/chat-utils/dspy.test.ts

WORKDIR /source/mlflow/server/js
RUN node yarn/releases/yarn-4.12.0.cjs install --immutable
RUN CI=true node yarn/releases/yarn-4.12.0.cjs test --runInBand --coverage=false src/shared/web-shared/model-trace-explorer/chat-utils/dspy.test.ts
RUN node yarn/releases/yarn-4.12.0.cjs build

# This is the exact backend image used before the UI backport. No pip install.
FROM ghcr.io/mlflow/mlflow:v3.18.0@sha256:257204c77980b0f3450a26eb6089e487603fcdd4509529eadaf88f90669f5c13
LABEL io.dspy-structure.mlflow.ui-fix="1cd67dd4fa89283d2253353f05d021f959e57fab"
RUN python -c "import shutil; shutil.rmtree('/usr/local/lib/python3.11/site-packages/mlflow/server/js/build')"
COPY --from=ui /source/mlflow/server/js/build /usr/local/lib/python3.11/site-packages/mlflow/server/js/build
