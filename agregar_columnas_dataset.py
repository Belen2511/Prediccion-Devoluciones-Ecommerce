import pandas as pd

# Ruta de tu archivo CSV original (asegúrate de ejecutar esto en la misma carpeta)
input_file = r'c:\Users\Belen\OneDrive\Desktop\Proyecto capstone\amazon_ecommerce_1M.csv'
output_file = r'c:\Users\Belen\OneDrive\Desktop\Proyecto capstone\amazon_ecommerce_1M_modificado.csv'

print("Cargando el dataset original (puede tardar unos segundos)...")
df = pd.read_csv(input_file)

# ==========================================
# 1. CREAR COLUMNA DE PEDIDOS (order_id)
# ==========================================
# Si un mismo usuario compró el mismo día, lo agrupamos bajo el mismo 'Pedido'.
print("Generando la columna de pedidos (order_id)...")
df['order_id'] = df.groupby(['user_id', 'purchase_date']).ngroup() + 1
# Le damos un formato bonito, por ejemplo: ORD-0000001
df['order_id'] = 'ORD-' + df['order_id'].astype(str).str.zfill(7)

# ==========================================
# 2. COLUMNA DE CLIENTES
# ==========================================
# El dataset actualmente tiene 'user_id'. Lo renombraremos a 'cliente_id' 
# para que coincida exactamente con la terminología de "clientes".
print("Ajustando la columna de clientes...")
df.rename(columns={'user_id': 'cliente_id'}, inplace=True)

# Opcional: Reordenar las columnas para que cliente_id y order_id queden al principio
cols = df.columns.tolist()
# Movemos order_id y cliente_id al principio
cols.insert(0, cols.pop(cols.index('order_id')))
cols.insert(0, cols.pop(cols.index('cliente_id')))
df = df[cols]

# ==========================================
# GUARDAR EL NUEVO DATASET
# ==========================================
print("Guardando el nuevo CSV con las columnas agregadas...")
df.to_csv(output_file, index=False)
print(f"¡Proceso finalizado! El nuevo archivo se guardó como: {output_file}")
