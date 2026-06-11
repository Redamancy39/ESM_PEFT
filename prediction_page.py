import streamlit as st
import pandas as pd
import plotly.express as px
import csv
from predictor import Predictor


@st.cache_resource
def get_predictor():
    try:
        return Predictor()
    except Exception as e:
        st.error(f"⚠️ 模型加载失败: {str(e)}")
        st.stop()


def show_predictor():
    """预测页面主函数（保持原有布局）"""
    predictor = get_predictor()

    # 侧边栏设置
    with st.sidebar:
        # 返回主页按钮
        if st.button("🏠 返回首页", use_container_width=True):
            st.session_state.show_predictor = False
            st.rerun()

        st.header("🔧 设置")
        confidence_threshold = st.slider("置信度阈值 (%)", 0, 100, 50)
        show_details = st.checkbox("显示详细分析", value=True)

        st.markdown("---")
        st.markdown("### 🧬 使用说明")
        st.markdown("""
        1. 选择输入方式：单条序列或CSV文件
        2. 输入/上传序列数据
        3. 点击预测按钮
        4. 查看结果并下载报告
        """)

    # 主界面
    st.title("🧬 Antimicrobial Peptide Predictor")
    st.caption("基于ESM2和迁移学习的抗菌肽预测研究 | 版本: 2.1.0")

    # 分栏布局
    col1, col2 = st.columns([2, 1])

    with col1:
        input_method = st.radio(
            "**选择输入方式**",
            ["✍️ 手动输入序列", "📤 上传 CSV 文件"],
            horizontal=True
        )

        if input_method == "✍️ 手动输入序列":
            seq = st.text_area(
                "**输入蛋白质序列**",
                placeholder="例: MLKLFKLKFF...",
                height=200
            )
            with st.expander("💡 示例序列"):
                st.code("""抗菌肽示例: SVLGKSVAKHLPHVVPVIAEKTG
非抗菌肽示例: MVSKGEELFTGVVPILVELDGDVNGQK""")
        else:
            uploaded_file = st.file_uploader(
                "**上传CSV文件**",
                type=["csv"]
            )
            if uploaded_file:
                try:
                    df = pd.read_csv(uploaded_file)
                    if "Seq" not in df.columns:
                        st.error("❌ CSV文件必须包含 'Seq' 列")
                    else:
                        st.success(f"✅ 成功读取 {len(df)} 条序列")
                        st.dataframe(df.head(3), use_container_width=True)
                except Exception as e:
                    st.error(f"文件读取失败: {str(e)}")

    with col2:
        st.markdown("### 📊 统计信息")
        stat_card = st.container()
        stat_card.markdown(f"""
        - 平均预测时间: 0.005s/seq
        - 最新更新: 2025-05-27
        """)

        with st.expander("🆘 即时帮助"):
            st.markdown("""
            **常见问题解答**
            - Q: 支持哪些氨基酸代码？
            A: 标准20种氨基酸单字母代码

            - Q: 批量预测限制？
            A: 单次最多支持500条序列

            - Q: 如何解释置信度？
            A: 数值越高表示模型越确定
            """)

    # 预测逻辑
    if st.button("🚀 开始预测", use_container_width=True):
        if input_method == "✍️ 手动输入序列":
            _handle_single_prediction(seq, predictor, confidence_threshold)
        else:
            _handle_batch_prediction(uploaded_file, predictor, confidence_threshold)


def _handle_single_prediction(seq, predictor, threshold):
    """处理单条预测"""
    if not seq.strip():
        st.warning("⚠️ 请输入有效序列")
        return

    with st.spinner("🔍 正在分析序列..."):
        try:
            preds, probs = predictor.predict([seq.strip()])

            st.subheader("📋 预测结果")
            col_result, col_viz = st.columns([1, 2])

            with col_result:
                if preds[0] and (probs[0] >= threshold / 100):
                    st.success(f"✅ 抗菌肽 (置信度: {probs[0]:.2%})")
                else:
                    st.error(f"❌ 非抗菌肽 (置信度: {1 - probs[0]:.2%})")
                st.metric("预测概率",
                          f"{probs[0]:.2%}",
                          delta=f"+{(probs[0] - 0.5):.2%}" if probs[0] > 0.5 else None)

            # with col_viz:
            #     fig = px.bar(x=["抗菌肽概率"],
            #                  y=[probs[0]],
            #                  color_discrete_sequence=["#2E86C1"],
            #                  range_y=[0, 1])
            #     fig.update_layout(showlegend=False,
            #                       margin=dict(l=20, r=20, t=30, b=20))
            #     st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"❌ 预测失败: {str(e)}")


def _handle_batch_prediction(uploaded_file, predictor, threshold):
    import csv

    if uploaded_file is None:
        st.warning("⚠️ 请先上传CSV文件")
    else:
        try:
            # 增强型文件读取
            def safe_read_csv(file):
                # 尝试自动检测分隔符
                content = file.getvalue().decode(errors='replace')
                sniffer = csv.Sniffer()
                dialect = sniffer.sniff(content.split("\n")[0])

                return pd.read_csv(
                    file,
                    sep=dialect.delimiter,
                    engine='python',
                    encoding_errors='replace'
                )

            # 显示文件原始内容（调试用）
            with st.expander("📄 查看文件内容"):
                st.text(uploaded_file.getvalue().decode(errors='replace')[:1000])

            # 读取并验证数据
            df = safe_read_csv(uploaded_file)

            # 列名规范化处理
            df.columns = df.columns.str.strip().str.upper()

            if df.empty:
                st.error("❌ 文件内容为空，请检查上传文件")
                st.stop()

            if "SEQ" not in df.columns:
                st.error(f"❌ 缺少SEQ列，检测到的列名：{list(df.columns)}")
                st.markdown("""
                    **正确格式要求：**
                    - 必须包含名为 `Seq` 的列（不区分大小写）
                    - 每行一个蛋白质序列
                    - 使用标准CSV格式（建议用Excel保存）
                    """)

                # 提供示例文件下载
                sample_df = pd.DataFrame({"SEQ": ["MLKLFKLKFF", "ACDEFGHIKL"]})
                st.download_button(
                    label="📥 下载示例文件",
                    data=sample_df.to_csv(index=False),
                    file_name="sample_sequences.csv",
                    mime="text/csv"
                )
                st.stop()

            # 数据清洗
            df = df.dropna(subset=["SEQ"])
            df["SEQ"] = df["SEQ"].astype(str).str.strip().str.upper()

            if df.empty:
                st.error("❌ 所有序列均为空，请检查数据")
                st.stop()

            # 显示预处理后的数据
            st.success(f"✅ 成功读取 {len(df)} 条有效序列")
            with st.expander("🔍 查看预处理数据（前5行）"):
                st.dataframe(df.head(), use_container_width=True)

            # 后续预测逻辑保持不变...

            with st.spinner("🚀 正在批量处理序列..."):
                # 初始化进度条
                progress_bar = st.progress(0)
                status_text = st.empty()

                # 分批次处理（防止内存溢出）
                batch_size = 50
                total = len(df)
                results = []

                for i in range(0, total, batch_size):
                    batch = df["SEQ"].iloc[i:i + batch_size].tolist()

                    # 更新进度
                    percent_complete = int(100 * (i + batch_size) / total)
                    progress_bar.progress(min(percent_complete, 100))
                    status_text.markdown(f"📊 正在处理第 {i + 1}-{min(i + batch_size, total)} 条 (共 {total} 条)")

                    try:
                        batch_preds, batch_probs = predictor.predict(batch)
                        results.extend(zip(batch_preds, batch_probs))
                    except Exception as e:
                        st.error(f"❌ 第 {i + 1} 条序列处理失败: {str(e)}")
                        results.extend([(False, 0.0)] * len(batch))  # 填充占位符

                # 处理完成
                progress_bar.progress(100)
                status_text.markdown(f"✅ 成功处理 {len(results)} 条序列")

                # 合并结果
                result_df = df.copy()
                result_df["预测结果"] = ["抗菌肽" if p else "非抗菌肽" for (p, _) in results]
                result_df["置信度"] = [f"{prob:.2%}" for (_, prob) in results]
                result_df["预测概率"] = [prob for (_, prob) in results]

                # 结果展示
                st.subheader("📋 批量预测结果")

                # 统计卡片
                amp_count = sum(1 for p in result_df["预测结果"] if p == "抗菌肽")
                st.metric("抗菌肽占比",
                          f"{amp_count / len(result_df):.2%}",
                          delta=f"识别到 {amp_count} 条抗菌肽")

                # 分栏布局
                col_table, col_chart = st.columns([3, 2])

                with col_table:
                    # 交互式表格
                    st.dataframe(
                        result_df.style.applymap(
                            lambda x: "background-color: #90EE90" if x == "抗菌肽" else "",
                            subset=["预测结果"]
                        ).format({"预测概率": "{:.2%}"}),
                        height=400,
                        use_container_width=True
                    )

                with col_chart:
                    # 可视化分析
                    fig = px.pie(
                        names=["抗菌肽", "非抗菌肽"],
                        values=[amp_count, len(result_df) - amp_count],
                        color_discrete_sequence=["#2E86C1", "#E74C3C"],
                        hole=0.3
                    )
                    fig.update_layout(
                        title="结果分布分析",
                        showlegend=True
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # 置信度分布直方图
                    fig_hist = px.histogram(
                        result_df,
                        x="预测概率",
                        nbins=20,
                        title="置信度分布",
                        color_discrete_sequence=["#2E86C1"]
                    )
                    fig_hist.update_layout(bargap=0.1)
                    st.plotly_chart(fig_hist, use_container_width=True)

                # 下载按钮
                csv = result_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 下载完整结果",
                    data=csv,
                    file_name="batch_prediction_results.csv",
                    mime="text/csv",
                    help="包含所有预测结果的CSV文件"
                )

        except Exception as e:
            st.error(f"❌ 文件处理失败: {str(e)}")
            st.stop()

