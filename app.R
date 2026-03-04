# app.R
install_if_missing <- function(pkgs){
  for(p in pkgs){
    if(!requireNamespace(p, quietly = TRUE)) install.packages(p)
  }
}
install_if_missing(c("shiny","xgboost","jsonlite"))

library(shiny)
library(xgboost)
library(jsonlite)

model_path <- file.path(getwd(), "xgb_model.json")
scaler_path <- file.path(getwd(), "scaler.json")

if (!file.exists(model_path) || !file.exists(scaler_path)) {
  stop("缺少模型文件：请先运行 train_model.R 生成 xgb_model.json 与 scaler.json，然后再运行 app.R")
}

scaler <- jsonlite::fromJSON(scaler_path)
bst <- xgb.load(model_path)

zscore <- function(x, mean, sd) (x - mean) / sd

# 风险等级阈值：如果你原网页用的不是 0.30/0.60，把这里改成原值
risk_level <- function(p){
  if (p < 0.30) return("低风险")
  if (p < 0.60) return("中风险")
  return("高风险")
}

# 临床指导意见：你如果有原网页文案，可以直接把这里替换成原文
clinical_advice <- function(p, life, sleep, family, qi, lung){
  lvl <- risk_level(p)
  tips <- c()

  if (lvl == "低风险") tips <- c(tips, "【总体建议】当前抑郁风险较低：建议保持规律作息、适度运动，并定期自我评估情绪状态。")
  if (lvl == "中风险") tips <- c(tips, "【总体建议】当前抑郁风险中等：建议加强睡眠管理与压力调适，必要时进行心理评估/随访。")
  if (lvl == "高风险") tips <- c(tips, "【总体建议】当前抑郁风险较高：建议尽快联系临床医生或心理专科，进行进一步评估与干预。")

  # 针对性提示（符合论文方向）
  if (!is.na(sleep) && sleep >= 8) tips <- c(tips, "【睡眠】PSQI较高：优先处理睡眠障碍（睡眠卫生、放松训练、必要时门诊评估）。")
  if (!is.na(life) && life <= 20) tips <- c(tips, "【生活满意度】评分偏低：建议增加社会支持、愉悦活动与可达成目标设定。")
  if (family == 0) tips <- c(tips, "【家庭支持】支持不足：建议引入家属沟通/照护者教育或同伴支持资源。")
  if (qi == 1) tips <- c(tips, "【中医体质】气郁体质：可在专业医师指导下结合情志调护与辨证调理。")
  if (lung == 1) tips <- c(tips, "【肿瘤类型】肺部肿瘤：建议提高心理筛查频率，纳入常规随访。")

  paste(tips, collapse = "\n")
}

ui <- fluidPage(
  tags$head(
    tags$style(HTML("
      body{background:#f2f5f9;font-family:'Microsoft YaHei',system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial;}
      .header{background:linear-gradient(90deg,#39a7ff,#6a5acd);color:#fff;text-align:center;padding:38px 16px;}
      .header h1{margin:0;font-size:38px;font-weight:800;}
      .header p{margin:10px 0 0 0;opacity:.95;}
      .container{max-width:1000px;margin:28px auto;padding:0 14px;}
      .grid{display:grid;grid-template-columns:1fr 1fr;gap:22px;}
      .card{background:#fff;border-radius:16px;padding:18px 18px 14px 18px;box-shadow:0 3px 10px rgba(0,0,0,.08);border:1px solid #eef0f6;}
      .card h3{margin:0 0 8px 0;font-size:18px;}
      .tip{background:#e9f3ff;padding:10px 12px;border-radius:10px;margin-top:10px;font-size:13px;color:#2d3a4b;line-height:1.45;}
      .btnwrap{display:flex;justify-content:center;margin:34px 0 10px;}
      .btn-primary{width:360px;height:62px;border-radius:999px;font-size:20px;font-weight:800;background:linear-gradient(90deg,#5c8df6,#7c4adf);border:none;}
      .result{margin-top:14px;text-align:center;font-size:22px;font-weight:800;}
      .sub{margin-top:10px;text-align:center;color:#566;white-space:pre-wrap;line-height:1.6;}
      .advice{max-width:1000px;margin:14px auto 0 auto;background:#fff;border-radius:16px;padding:16px 18px;box-shadow:0 3px 10px rgba(0,0,0,.08);border:1px solid #eef0f6;white-space:pre-wrap;line-height:1.65;}
      @media (max-width:860px){.grid{grid-template-columns:1fr;}}
    "))
  ),

  div(class="header",
      h1("抑郁风险预测系统"),
      p("基于XGBoost机器学习模型的个体化抑郁风险评估"),
      p("请输入量表原始分数，系统将自动进行标准化处理")
  ),

  div(class="container",
      div(class="grid",
          div(class="card",
              h3("生活满意度评分"),
              numericInput("life", NULL, value = 30, min = 0, step = 1),
              div(class="tip", HTML("评分范围：1-30分<br>说明：分数越高表示生活满意度越高"))
          ),
          div(class="card",
              h3("睡眠质量评分"),
              numericInput("sleep", NULL, value = 2, min = 0, max = 21, step = 1),
              div(class="tip", HTML("评分范围：0-21分（PSQI）<br>说明：分数越高表示睡眠质量越差"))
          ),
          div(class="card",
              h3("家庭支持状况"),
              selectInput("family", NULL, choices = c("有"=1,"无"=0), selected = 1),
              div(class="tip", "说明：评估家庭成员的情感支持和实际帮助")
          ),
          div(class="card",
              h3("中医体质类型"),
              selectInput("qi", NULL, choices = c("非气郁质"=0,"气郁质"=1), selected = 0),
              div(class="tip", "说明：气郁体质与情绪调节能力相关")
          ),
          div(class="card",
              h3("肺部肿瘤情况"),
              selectInput("lung", NULL, choices = c("否"=0,"是"=1), selected = 0),
              div(class="tip", "说明：是否诊断为肺部肿瘤")
          )
      ),

      div(class="btnwrap",
          actionButton("go", "开始预测", class="btn-primary")
      ),

      div(class="result", textOutput("result_title")),
      div(class="sub", textOutput("result_sub")),
      div(class="advice",
          tags$h3(style="margin:0 0 10px 0;font-size:16px;","临床指导意见"),
          verbatimTextOutput("advice", placeholder = TRUE)
      )
  )
)

server <- function(input, output, session){

  pred <- eventReactive(input$go, {

    life <- as.numeric(input$life)
    sleep <- as.numeric(input$sleep)
    family <- as.numeric(input$family)
    qi <- as.numeric(input$qi)
    lung <- as.numeric(input$lung)

    life_z <- zscore(life, scaler$life_mean, scaler$life_std)
    sleep_z <- zscore(sleep, scaler$sleep_mean, scaler$sleep_std)

    x <- matrix(c(life_z, sleep_z, family, qi, lung), nrow=1)
    d <- xgb.DMatrix(x, feature_names = scaler$feature_names)

    p <- as.numeric(predict(bst, d))
    p <- max(min(p, 1), 0)

    list(p=p, lvl=risk_level(p), advice=clinical_advice(p, life, sleep, family, qi, lung))
  })

  output$result_title <- renderText({
    r <- pred()
    if (is.null(r)) return("尚未预测")
    sprintf("抑郁风险概率：%.1f%%（%s）", r$p*100, r$lvl)
  })

  output$result_sub <- renderText({
    r <- pred()
    if (is.null(r)) return("")
    "说明：概率由训练好的XGBoost模型输出；风险等级阈值可根据原网页/临床需求调整。"
  })

  output$advice <- renderText({
    r <- pred()
    if (is.null(r)) return("点击“开始预测”后生成临床指导意见。")
    r$advice
  })
}

shinyApp(ui, server)
