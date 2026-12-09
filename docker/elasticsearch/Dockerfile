ARG ELASTIC_VERSION=8.19.23
FROM docker.elastic.co/elasticsearch/elasticsearch:${ELASTIC_VERSION}

# analysis-ik 版本必须与 Elasticsearch 保持一致。设置 IK_PLUGIN_URL 后可构建
# 带插件的镜像；不安装插件时，PDFBookParser 会自动切换到内置 cjk 分析器。
ARG IK_PLUGIN_URL=""
RUN if [ -n "$IK_PLUGIN_URL" ]; then \
      bin/elasticsearch-plugin install --batch "$IK_PLUGIN_URL"; \
    fi
