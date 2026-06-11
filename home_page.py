import streamlit as st
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS = [
    ("训练集", "training_data.csv", "train_set.csv", "包含 6614 条标注数据"),
    ("验证集", "val_data.csv", "val_set.csv", "包含 1654 条验证数据"),
    ("独立测试集", "independent_test.csv", "test_set.csv", "包含 1654 条数据"),
]


def show_home():
    """展示欢迎页面和模型介绍"""

    # 全屏背景样式
    st.markdown("""
    <style>
        /* 欢迎标题样式 */
        .welcome-header {
            background: linear-gradient(135deg, #2E86C1 0%, #154360 100%);
            padding: 4rem 2rem;
            border-radius: 15px;
            box-shadow: 0 10px 20px rgba(0,0,0,0.2);
            color: white;
            margin-bottom: 3rem;
        }

        /* 功能卡片样式 */
        .feature-card {
            padding: 2rem;
            background: rgba(255,255,255,0.95);
            border-radius: 12px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            margin: 1.5rem 0;
        }

        /* ---------- 新增导航菜单样式 ---------- */

        /* 导航菜单标题样式 */
        [data-testid="stSidebar"] h1 {
            font-size: 28px !important;  /* 原24px调整为28px */
            margin-bottom: 1.5rem !important;  /* 增加下边距 */
            letter-spacing: 1px;  /* 添加字间距 */
        }

        /* 导航选项字体调整 */
        div[role="radiogroup"] label {
            font-size: 18px !important;  /* 从16px调大到18px */
            padding: 12px 20px !important;  /* 增加内边距 */
            transition: all 0.3s !important;  /* 添加过渡动画 */
        }

        /* 选中状态强调效果 */
        div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child {
            border-color: #F4D03F !important;  /* 选中框颜色改为主题黄色 */
            box-shadow: 0 2px 4px rgba(244,208,63,0.2);  /* 添加阴影效果 */
        }

        /* 鼠标悬停效果 */
        div[role="radiogroup"] label:hover {
            background: rgba(46,134,193,0.1) !important;
            transform: translateX(5px);
        }
    </style>
    """, unsafe_allow_html=True)

    # 侧边栏导航
    with st.sidebar:
        st.title("🧬 导航菜单")
        nav_options = {
            "🏠 项目主页": "home",
            "🚀 开始预测": "predict"
        }
        selected = st.radio(
            "选择页面",
            options=list(nav_options.keys()),
            label_visibility="collapsed"
        )

        # 更新会话状态
        if nav_options[selected] == "predict":
            st.session_state.show_predictor = True
            st.rerun()

        st.markdown("---")
        st.markdown("### 📥 数据下载")

        # 数据下载菜单
        with st.expander("选择数据集(点击下方按钮下载)"):
            available_count = 0
            for label, source_name, download_name, description in DATASETS:
                source_path = PROJECT_ROOT / "data" / source_name
                col1, col2 = st.columns([2, 3])
                with col1:
                    if source_path.exists():
                        available_count += 1
                        st.download_button(
                            label=label,
                            data=source_path.read_text(encoding="utf-8"),
                            file_name=download_name,
                            mime="text/csv",
                        )
                    else:
                        st.button(label, disabled=True, use_container_width=True)
                with col2:
                    st.caption(description)

            if available_count == 0:
                st.caption("公开仓库不包含原始研究数据，数据放置方式见 data/README.md。")

    # 标题区
    with st.container():
        st.markdown("""
        <div class="welcome-header">
            <h1 style='text-align: center; color: white;'>基于ESM2和迁移学习的</h1>
            <h3 style='text-align: center; color: #F4D03F;'>抗菌肽预测研究网页</h3>
        </div>
        """, unsafe_allow_html=True)

    # 三栏布局
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        # 开始按钮
        if st.button("🚀 开始预测", use_container_width=True,
                     help="点击进入预测界面"):
            st.session_state.show_predictor = True
            st.rerun()

    # 技术介绍
    with st.container():
        st.markdown("""
        <div class="feature-card">
            <h2>📚 研究背景</h2>
            <p style='text-align: justify;'>
            近年来，由于多重耐药病原体引发的传染病爆发频率不断上升，抗生素耐药性问题已成为全球公共卫生领域的重要关注点。当前，抗菌肽的识别主要分为湿实验法与计算机辅助识别法。然而，涉及蛋白质的湿实验法设计复杂、耗时较长且成本高昂，传统抗菌肽发现依赖实验筛选，存在通量低、成本高等瓶颈，使用湿实验法进行大规模抗菌肽识别具有较大挑战。
            因此，计算机辅助识别方法对于抗菌肽识别任务具有重大的现实意义与实用价值。建立一个高效、智能的计算工具，能够快速、准确地预测抗菌肽，对于加速抗菌肽药物的研发以应对未来病毒威胁具有至关重要的作用。
            </p>
        </div>
        """, unsafe_allow_html=True)

    # 两栏布局（文字+流程图）
    col_text, col_img = st.columns([2, 2])

    with col_text:
        st.markdown("""
        <div class="feature-card">
            <h2>🧠 模型架构</h2>
            <p style='text-align: justify;'>
            本研究构建了一个多阶段的蛋白质序列识别框架，整体流程如右图所示，主要分为三个阶段：蛋白质语言模型微调阶段（IA³微调策略）、特征表示和特征提取阶段（局部特征与全局特征融合）、分类阶段（抗菌肽与抗病毒肽筛选）。模型主体由基于IA³微调方法的蛋白质语言模型ESM2组成，结合卷积神经网络与注意力机制提取多尺度结构特征，最后通过增强型多层感知机完成抗菌肽和后续的抗病毒肽分类任务。
            <ul>
                <li><b>第一阶段：</b>IA3微调策略 + ESM2 </li>
                <li><b>第二阶段：</b>特征表示 + 混合特征提取（CNN+Attention）</li>
                <li><b>第三阶段：</b>增强型MLP分类器实现多任务判别</li>
            </ul>
            <p>实验表明，模型在多个评价维度上均表现稳定，整体性能均衡，Accuracy为0.8011，Precision为0.7971，Recall为0.8247，Specificity为0.7759，F1-score为0.8103，AUC为0.8554，体现出较强的鲁棒性和实用性。
综上所述，基于IA3微调的ESM2模型在本任务中展现出良好的收敛速度、判别性特征学习能力以及全面的性能表现</p>
        </div>
        """, unsafe_allow_html=True)

    with col_img:
        st.markdown("""
        <div class="feature-card">
            <h4>🔬 模型流程图</h4>
        </div>
        """, unsafe_allow_html=True)

        # 使用Streamlit原生方法显示图片
        try:
            st.image(
                "assets/模型流程图.png",
                use_container_width=True,
                caption="本研究提出的抗菌肽识别模型总体框架"
            )
        except FileNotFoundError:
            st.error("⚠️ 流程图文件未找到，请检查assets目录")
        except Exception as e:
            st.error(f"图片加载失败: {str(e)}")

    # 技术优势
    with st.container():
        st.markdown("""
        <div class="feature-card">
            <h2>✨ 系统优势</h2>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem;">
                <div style="text-align: center; padding: 1rem;">
                    <h3>⚡ 快速预测</h3>
                    <p>0.005秒/序列</p>
                </div>
                <div style="text-align: center; padding: 1rem;">
                    <h3>🎯 高准确率</h3>
                    <p>各项评估指标均在0.8以上</p>
                </div>
                <div style="text-align: center; padding: 1rem;">
                    <h3>📈 可扩展性</h3>
                    <p>支持多任务扩展</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
